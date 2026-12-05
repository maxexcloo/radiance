"""Stream trained temporal blocks and a continuous BF16 CPU reference, one checkpoint shard at a time."""
import argparse
import ast
import ctypes
import json
import os
import resource
import subprocess
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from prototype.seedvr2.check_block0_input import reference_timestep
from prototype.seedvr2.check_full_still import errors, read_bf16, write_bf16
from prototype.seedvr2.check_nadit_blocks import reference_block, trace_blocks
from prototype.seedvr2.check_temporal_windows import (
    SOURCE,
    axis_labels,
    contents,
    reference,
)
from prototype.seedvr2.check_vae_encoder import reference_latent
from prototype.seedvr2.check_window_attention import attend_window, check_outputs
from prototype.seedvr2.fetch_block0_fixture import MODEL_SHA256, digest
from prototype.seedvr2.prepare_block0_input import fixed_positive


def geometry(ref, shape, shifted):
    window = ref.get_window_op("720pswin_by_size_bysize" if shifted else "720pwin_by_size_bysize")
    slices = window(shape, (4, 3, 3))
    pack, _, shapes, _ = ref.window_idx(torch.tensor([shape]), lambda x: [x[s] for s in slices])
    pos, _ = ref.get_freqs(SimpleNamespace(get_axial_freqs=axis_labels), shapes, torch.full((len(slices), 1), 58))
    return pack(torch.arange(shapes.prod(-1).sum())), pos.T.int(), shapes.prod(-1).tolist()


def pinned_attention(upstream):
    path = "src/models/dit_3b/attention.py"
    function = next(n for n in ast.parse(contents(upstream, SOURCE, path)).body
                    if isinstance(n, ast.FunctionDef) and n.name == "pytorch_varlen_attention")
    scope = {"torch": torch, "F": F}
    exec(compile(ast.Module([function], []), path, "exec"), scope)  # noqa: S102 -- pinned CPU SDPA only
    return scope[function.name]


def check_passes(build, still):
    # The complete still operator issues and all uploaded indices/frequencies must agree.
    def trace(plugin, first):
        env = {**os.environ, "SEEDVR2_FIRST_BLOCK": str(first), "SEEDVR2_BLOCK_COUNT": "1"}
        cmd = [build / "trace", plugin, "--denoise", "784", "551", "304", "464"]
        return subprocess.check_output(cmd, input=bytes(128 * 42 * 4), env=env)
    for first in (0, 1):
        assert trace(still, first) == trace(build / "block.so", first)
    for cap, rows, t, h, w, txt in ((179, 6, 3, 2, 4, 58), (180, 5, 3, 2, 4, 58),
                                     (180, 6, 3, 2, 3, 58), (180, 6, 3, 2, 4, 57)):
        args = [build / "trace", build / "block.so", "--vstep", *map(str, (cap, rows, t, h, w, txt))]
        result = subprocess.run(args, capture_output=True, check=False)
        assert result.returncode == 1 and b"issue\t" not in result.stdout, args
    print("Verified identical T=1 regular/shifted still traces and four pre-issue VSTEP rejections")


def cross_frame_attention(names, layout, index, sdpa):
    order, pos, lengths = layout
    prefix = f"dit.block{index}"
    n = len(order) + 58 * len(lengths)
    qkv = names[prefix + ".joint_qkv"][:n].view(n, 3, 20, 128)
    cu = names[prefix + ".cu_seqlens"][:len(lengths) + 1]
    check_outputs(qkv, cu, names, order, lengths, prefix, roundoff=8e-6)
    full, separate, native = [], [], []
    pinned = sdpa(*qkv.unbind(1), cu, cu)
    for begin, times, count in zip(cu[:-1].tolist(), pos[0].split(lengths), lengths, strict=True):
        if times.unique().numel() == 1:
            continue
        part = qkv[begin:begin + count + 58]
        expected = pinned[begin:begin + count]
        actual = names[prefix + ".attended"][begin:begin + count].view_as(expected)
        for frame in times.unique():
            select = times == frame
            frame_only = torch.cat((part[:count][select], part[count:]))
            restricted = attend_window(frame_only, False)[:int(select.sum())]
            separate.append(restricted)
            full.append(expected[select])
            native.append(actual[select])
    assert native
    native, full, separate = map(torch.cat, (native, full, separate))
    mixed_error = errors(native, full)["relative_l2"]
    isolated_error = errors(native, separate)["relative_l2"]
    assert mixed_error < 0.005 and mixed_error < isolated_error
    return {"mixed_sdpa_relative_l2": mixed_error, "frame_isolated_relative_l2": isolated_error}


def project(raw, noise, mode):
    cond = torch.cat((noise, mode, torch.ones_like(mode[..., :1])), -1)
    frames, height, width, _ = cond.shape
    patches = cond.reshape(frames, height // 2, 2, width // 2, 2, 33).permute(0, 1, 3, 2, 4, 5).reshape(-1, 132)
    return F.linear(patches.float(), raw.get_tensor("vid_in.proj.weight").float(),
                    raw.get_tensor("vid_in.proj.bias").float()).bfloat16()


def run(full, sampler, encoder, upstream, build, output):
    model = full / "model"
    index_path = model / "model.safetensors.index.json"
    assert digest(index_path) == "743711dc2635d598044a0936067fff81639df3689eaca95d6d0ac5d11695a648"
    index = json.loads(index_path.read_text())
    assert index["metadata"]["source_sha256"] == MODEL_SHA256
    owners = index["weight_map"]
    source = full / "source.safetensors"
    text = load_file(model / owners["dit.positive_hidden"])["dit.positive_hidden"]
    visual = read_bf16(sampler / "projected.bf16", (6, 2560))
    noise = read_bf16(sampler / "shared-noise.bf16", (3, 2, 4, 16))
    native_mode = read_bf16(sampler / "encoded-7.bf16", noise.shape)
    rgb = torch.frombuffer(bytearray((sampler / "source.rgb").read_bytes()), dtype=torch.uint8).reshape(7, 16, 32, 3)
    ref = reference(upstream)
    sdpa = pinned_attention(upstream)
    check_passes(build, full / "build/block.so")
    # The seven source frames acquire the preceding two frames in reversed order at the tail.
    padded = rgb[[0, 1, 2, 3, 4, 5, 6, 5, 4]].permute(3, 0, 1, 2).float()
    with safe_open(encoder, framework="pt") as enc:
        mode = reference_latent(enc, (padded / 255 - 0.5) / 0.5, torch.bfloat16)
    with safe_open(source, framework="pt") as raw:
        assert torch.equal(visual, project(raw, noise, native_mode))
        continuous = {"vid": project(raw, noise, mode),
                      "txt": F.linear(fixed_positive(full / "pos_emb.pt"), raw.get_tensor("txt_in.weight").bfloat16(),
                                      raw.get_tensor("txt_in.bias").bfloat16())}
        keys = raw.keys()
        time = reference_timestep({k: raw.get_tensor(k) for k in keys if k.startswith("emb_in.")})
    assert torch.equal(text, continuous["txt"])
    native = {"vid": visual, "txt": text}
    print("Independent VAE source mode and input projection", errors(native_mode, mode), errors(visual, continuous["vid"]))
    library = ctypes.CDLL(str(full / "build/libmmrope_ref.so"))
    output.mkdir(exist_ok=True)

    def block(i, state, grid, layout):
        weights = load_file(model / owners[f"dit.block{i}.rotary_coefficients"])
        names = trace_blocks(build / "trace", build / "block.so", library, weights,
                             {"dit.hidden": state["vid"], "dit.txt_hidden": state["txt"]},
                             [layout], i, grid[1], grid[2], frames=grid[0])
        return names

    def parameters(i):
        with safe_open(source, framework="pt") as raw:
            keys = raw.keys()
            return {k: raw.get_tensor(k) for k in keys if k.startswith(f"blocks.{i}.")}

    # A second, fresh 17-frame RGB input yields five latent planes and multi-frame windows.
    t, y, x, c = torch.meshgrid(torch.arange(17), torch.arange(16), torch.arange(32), torch.arange(3), indexing="ij")
    pixels = (47 * t + 11 * y + 7 * x + 53 * c + (t % 3) * y * x).byte().permute(3, 0, 1, 2)
    with safe_open(encoder, framework="pt") as enc, safe_open(source, framework="pt") as raw:
        probe_mode = reference_latent(enc, (pixels.float() / 255 - 0.5) / 0.5, torch.bfloat16)
        probe_noise = torch.randn(probe_mode.shape, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(519))
        probe = {"vid": project(raw, probe_noise, probe_mode), "txt": text}
    write_bf16(output / "probe-input.bf16", probe["vid"])
    probe_reference = probe
    for i in (0, 1):
        grid = (5, 1, 2)
        layout = geometry(ref, grid, bool(i))
        names = block(i, probe, grid, layout)
        print(f"Block {i} cross-frame probe, lengths {layout[2]}", cross_frame_attention(names, layout, i, sdpa), flush=True)
        # Block-local reference starts from the same real incoming states for a direct numerical bound.
        raw = parameters(i)
        reference_block(raw, i, probe, time, layout, names, True)
        probe_reference = reference_block(raw, i, probe_reference, time, layout, names, False,
                                          lambda *args: None, sdpa)
        probe = {k: names[f"dit.block{i}.{k}.output"][:len(v)].clone() for k, v in probe.items()}
        print(f"Block {i} probe continuous visual", errors(probe["vid"], probe_reference["vid"]))
        write_bf16(output / f"probe-{i}-vid.bf16", probe["vid"])
        write_bf16(output / f"probe-{i}-txt.bf16", probe["txt"])
        del raw, names
    grid = (3, 1, 2)
    layouts = [geometry(ref, grid, shifted) for shifted in (False, True)]
    with (output / "blocks.jsonl").open("w") as log:
        for i in range(32):
            layout = layouts[i % 2]
            names = block(i, native, grid, layout)
            raw = parameters(i)
            local = {}
            def measure(name, actual, expected, limit, local=local):
                local[name] = errors(actual, expected)
                assert local[name]["relative_l2"] <= limit, (name, local[name])
            reference_block(raw, i, native, time, layout, names, True, measure)
            continuous = reference_block(raw, i, continuous, time, layout, names, False, lambda *args: None, sdpa)
            native = {k: names[f"dit.block{i}.{k}.output"][:len(v)].clone() for k, v in native.items()}
            drift = {k: errors(v, continuous[k]) for k, v in native.items()}
            del raw, names
            print(json.dumps({"i": i, "local": local, "continuous": drift,
                              "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}), file=log, flush=True)
            print(f"Block {i:02d} continuous visual relative L2 {drift['vid']['relative_l2']:.7g}", flush=True)
    for key, state in (("native", native), ("reference", continuous)):
        write_bf16(output / f"{key}-vid.bf16", state["vid"])
        write_bf16(output / f"{key}-txt.bf16", state["txt"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("full", "sampler", "encoder", "upstream", "build", "output"):
        p.add_argument(name, type=Path)
    with torch.inference_mode():
        run(**vars(p.parse_args()))
