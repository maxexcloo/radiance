"""Replay the native block-zero Q/K and joint packing stage on the four pinned QKV rows."""
import argparse
import ctypes as c
import subprocess
from itertools import pairwise
from pathlib import Path

import torch
from safetensors.torch import load_file, save

from prototype.seedvr2.check_patch_input import replay_ops
from prototype.seedvr2.check_window_attention import check_outputs


def reference(qkv, positions, gains, frequencies):
    qk = qkv[:, :2]
    normalised = qk / torch.sqrt(qk.square().mean(-1, keepdim=True) + 1e-5)
    normalised = normalised * gains[None, :, None, :]
    # NaMMRotaryEmbedding3d + rotary-embedding-torch 0.5.3, for [head, sequence, lane].
    phase = torch.einsum("ar,f->raf", positions.bfloat16(), frequencies)
    phase = phase.flatten(1).repeat_interleave(2, dim=-1).float()[:, None, None, :]
    left = normalised[..., :126].float()
    even, odd = left.reshape(*left.shape[:-1], 63, 2).unbind(-1)
    quarter_turn = torch.stack((-odd, even), dim=-1).flatten(-2)
    rotated = (left * phase.cos() + quarter_turn * phase.sin()).bfloat16()
    result = qkv.clone()
    result[:, :2] = torch.cat((rotated, normalised[..., 126:]), dim=-1)
    return result, normalised


def sample_rows(values, count):
    # These four rows are the numerical fixture. Populate other rows to exercise window boundaries.
    ids = torch.arange(count) % 4
    ids[[0, 1, 29, 57]] = torch.arange(4)
    return values[ids]


def geometry(ys, xs):
    height, width = ys[-1], xs[-1]
    grid = torch.arange(height * width).view(height, width)
    order, positions, lengths = [], [], []
    for x0, x1 in pairwise(xs):
        for y0, y1 in pairwise(ys):
            window = grid[y0:y1, x0:x1].flatten()
            order.append(window)
            positions.append(torch.stack((torch.full_like(window, 58),
                                          window // width - y0, window % width - x0)))
            lengths.append(len(window))
    return torch.cat(order), torch.cat(positions, dim=1).int(), lengths


def replay_case(trace, plugin, library, weights, sample, ys, xs, full=None):
    order, vid_positions, lengths = geometry(ys, xs)
    rows, text = len(order), 58
    joint = rows + len(lengths) * text
    capacity = joint + 1

    def command(limit):
        return [trace, plugin, "--denoise", str(limit), str(rows), str(16 * ys[-1]), str(16 * xs[-1])]

    rejected = subprocess.run(command(joint - 1), check=False, capture_output=True, text=True)
    assert rejected.returncode and "issue\t" not in rejected.stdout and "upload\t" not in rejected.stdout
    table = weights["dit.block0.rotary_coefficients"]
    lines = subprocess.check_output(command(capacity), input=table.numpy().tobytes()).decode().splitlines()
    assert "weight\t1\tdit.block0.rotary_coefficients\tf32\t128\t42" in lines
    ids = [line.split("\t")[1] for line in lines if line.startswith("op\t")]
    stream = ["cast", "pixel_norm", "mul_weight", *(["ds41_rope_rows"] * 3), "cast"]
    schedule = ["iota", *stream, *stream, "gather_rows2", "attn_dense", "scatter_rows", "seg_mean"]
    assert [line.split("\t")[2] for line in lines if line.startswith("op\t")] == schedule

    declarations = [line.split("\t") for line in lines if line.startswith("buffer\t")]
    buf = {fields[2]: fields[1] for fields in declarations}
    attn_id = ids[schedule.index("attn_dense")]
    issue = [
        "issue", attn_id, str(joint),
        *(f"b,{buf['dit.block0.joint_qkv']},{offset},{joint},2560" for offset in (0, 2560, 5120)),
        f"b,{buf['dit.block0.cu_seqlens']},0,{len(lengths) + 1},0",
        f"b,{buf['dit.block0.attended']},0,{joint},0",
    ]
    assert "\t".join(issue) in lines

    def stream_limits(count, capacity):
        return [(count, capacity), (40 * count, 40 * capacity), *([(count, capacity)] * 5)]

    limits = [(58, 58), *stream_limits(rows, capacity - text),
              *stream_limits(text, text), (joint, capacity), (joint, capacity), (joint, capacity),
              (joint - rows, capacity)]
    if full is None:
        vid = sample_rows(sample["vid.qkv"], rows)[order]
        txt = sample_rows(sample["txt.qkv"], text)
    else:
        vid, txt = full["vid.qkv"][order], full["txt.qkv"]
        for branch, values in (("vid", vid), ("txt", txt)):
            assert torch.equal(values[[0, 1, 29, 57]].view(torch.int16), sample[branch + ".qkv"].view(torch.int16))
    inputs = {"dit.block0.window_qkv": vid.flatten(1), "dit.block0.txt.qkv": txt.flatten(1)}
    names, issued = replay_ops(lines, library, weights, inputs, dict(zip(ids, limits, strict=True)))
    assert issued == schedule
    assert torch.equal(names["dit.block0.rotary_table"], table)
    txt_positions = torch.arange(text, dtype=torch.int32).repeat(3, 1)
    if len(lengths) == 1:
        selected = [0, 1, 29, 57]
        assert torch.equal(vid_positions[:, selected], sample["vid.positions"])
        assert torch.equal(txt_positions[:, selected], sample["txt.positions"])
    for axis, positions in enumerate(vid_positions):
        assert torch.equal(names[f"dit.block0.window_pos{axis}"][:rows], positions)
    assert torch.equal(names["dit.block0.text_positions"], txt_positions[0])

    freq = sample["frequencies"]
    fixed = torch.cat((freq.repeat_interleave(2).repeat(3) == 0, torch.ones(2, dtype=torch.bool)))
    expected = {}
    for branch, name, values, positions in (("vid", "window_qkv", vid, vid_positions),
                                            ("txt", "txt.qkv", txt, txt_positions)):
        gains = torch.stack([sample[f"{branch}.norm_{part}.weight"] for part in ("q", "k")])
        result, norm = reference(values, positions, gains, freq)
        actual = names["dit.block0." + name][:len(values)].reshape_as(values)
        torch.testing.assert_close(actual[:, :2].view(torch.int16), result[:, :2].view(torch.int16), atol=0, rtol=0)
        assert torch.equal(actual[:, :2, :, fixed], norm[..., fixed])
        assert torch.equal(actual[:, :2, :, 126:].view(torch.int16), norm[..., 126:].view(torch.int16))
        assert torch.equal(actual[:, 2].view(torch.int16), values[:, 2].view(torch.int16))
        expected[branch] = result

    parts = [part for chunk in expected["vid"].split(lengths) for part in (chunk, expected["txt"])]
    packed = names["dit.block0.joint_qkv"]
    assert torch.equal(packed[:joint].view(torch.int16), torch.cat(parts).flatten(1).view(torch.int16))
    assert not packed[joint:].count_nonzero()
    bounds = torch.tensor([0, *(n + text for n in lengths)]).cumsum(0)
    actual_bounds = names["dit.block0.cu_seqlens"][:len(bounds)]
    assert torch.equal(actual_bounds, bounds)
    print(f"{ys[-1]}x{xs[-1]} patch grid, windows {lengths}, cu_seqlens {bounds.tolist()}: "
          f"{(rows + text) * 2 * 20 * 128:,} Q/K values and {joint} packed rows match exactly.")
    native = {"qkv": packed[:joint].reshape(joint, 3, 20, 128), "cu_seqlens": actual_bounds}
    return native, check_outputs(native["qkv"], actual_bounds, names, order, lengths)


def check(fixture, shard, libref, trace, regular, shifted, full_qkv, joint_fixture, attention_fixture=None):
    library = c.CDLL(str(libref.resolve()))
    sample, weights = load_file(fixture), load_file(shard)
    raw = bytes(sample["frequencies"].to(torch.float8_e4m3fn).view(torch.uint8).tolist())
    assert raw.hex() == "38322d29231e19140f0a0604030201010000000000"
    # A 129-wide local window exceeds the pinned runner's spatial table cap.
    rejected = subprocess.run([trace, regular, "--denoise", "188", "129", "16", "2064"], check=False, capture_output=True)
    assert rejected.returncode and b"issue\t" not in rejected.stdout and b"upload\t" not in rejected.stdout
    real, attended = replay_case(trace, regular, library, weights, sample, [0, 2], [0, 29], load_file(full_qkv))
    replay_case(trace, regular, library, weights, sample, [0, 17, 19], [0, 25, 29])
    replay_case(trace, shifted, library, weights, sample, [0, 8, 19], [0, 12, 29])
    with joint_fixture.open("xb") as file:
        file.write(save(real))
    if attention_fixture is not None:
        with attention_fixture.open("xb") as file:
            file.write(save(attended))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "shard", "libref", "trace", "regular", "shifted", "full_qkv", "joint_fixture"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--attention-fixture", type=Path)
    check(**vars(parser.parse_args()))
