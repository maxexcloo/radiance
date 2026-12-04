"""CPU replay of consecutive SeedVR2 still blocks against independent per-window PyTorch operations."""
import argparse
import ctypes
import os
import subprocess
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save

from prototype.seedvr2.check_block0_feedforward import modulate
from prototype.seedvr2.check_block0_input import reference_timestep
from prototype.seedvr2.check_mmrope import geometry
from prototype.seedvr2.check_mmrope import reference as rotary
from prototype.seedvr2.check_patch_input import replay as project_patches
from prototype.seedvr2.check_patch_input import replay_ops
from prototype.seedvr2.check_window_attention import attend_window, check_outputs
from prototype.seedvr2.fetch_block0_fixture import SHARD_SHA256, digest
from prototype.seedvr2.prepare_block0_input import timestep
from prototype.seedvr2.prepare_nadit_block import block_weights
from prototype.seedvr2.prepare_patch_input import convert as convert_patch


def compare(name, actual, expected, relative_limit):
    assert actual.shape == expected.shape
    error = actual.float() - expected.float()
    exact = int((actual == expected).sum())
    relative = float(error.norm() / expected.float().norm())
    print(f"{name}: {exact}/{actual.numel()} exact, max abs {float(error.abs().max()):.7g}, relative L2 {relative:.7g}.")
    assert relative <= relative_limit
    return exact


def compare_seeded(name, actual, expected):
    exact = compare(name, actual, expected, 0.0002)
    assert actual.numel() - exact <= actual.numel() // 1000


def trace_blocks(trace, plugin, library, weights, inputs, layouts, first, height, width, frames=None):
    rows = (frames or 1) * height * width
    counts = [len(lengths) for _, _, lengths in layouts]
    joint_capacity = rows + 58 * max(counts) + 1
    visual_capacity = joint_capacity - 58
    indices = range(first, first + len(layouts))
    coefficients = [f"dit.block{i}.rotary_coefficients" for i in indices]
    tables = b"".join(weights[key].numpy().tobytes() for key in coefficients)
    cmd = ([trace, plugin, "--denoise", str(joint_capacity), str(rows), str(16 * height), str(16 * width)]
           if frames is None else [trace, plugin, "--vstep", str(joint_capacity), str(rows),
                                   str(frames), str(2 * height), str(2 * width), "58"])
    lines = subprocess.check_output(cmd, input=tables,
                                    env={**os.environ, "SEEDVR2_FIRST_BLOCK": str(first),
                                         "SEEDVR2_BLOCK_COUNT": str(len(layouts))}).decode().splitlines()
    weight_ids = {r[2]: r[1] for line in lines if (r := line.split("\t"))[0] == "weight"}
    assert [line.split("\t")[1] for line in lines if line.startswith("lookup\t")] == [weight_ids[k] for k in coefficients]
    assert set(weight_ids) == set(weights) and sum(line.startswith("weight\t") for line in lines) == len(weights)
    ids = [line.split("\t")[1] for line in lines if line.startswith("op\t")]
    visual, txt = (rows, visual_capacity), (58, 58)

    def rope(m):
        return [m, (40 * m[0], 40 * m[1]), *([m] * 5)]

    limits = []
    for i, windows in zip(indices, counts, strict=True):
        final = i == 31
        joint = (rows + 58 * windows, joint_capacity)
        limits.extend([*([visual] * 4), *([txt] * (2 if final else 4)), visual, txt, *rope(visual), *rope(txt),
                       joint, joint, joint, (58 * windows, joint_capacity), *([visual] * 3), *([txt] * (2 if final else 3)),
                       *([visual] * 8), *([txt] * (1 if final else 8))])
    names, issued = replay_ops([line for line in lines if not line.startswith("lookup\t")],
                               library, weights, inputs, dict(zip(ids, limits, strict=True)))
    assert len(issued) == len(limits)
    return names


def modulation(raw, base, branch, time):
    modes = ("attn_shift", "attn_scale", "attn_gate", "mlp_shift", "mlp_scale", "mlp_gate")
    return [time[k::6] + raw[f"{base}.ada.{branch}.{mode}"].bfloat16() for k, mode in enumerate(modes)]


def qk_gains(raw, base, branch):
    return torch.stack([raw[f"{base}.attn.norm_{part}.{branch}.weight"].bfloat16() for part in ("q", "k")])


def normalised_input(x, shift, scale, bypass):
    if bypass:
        return x / torch.sqrt(x.square().mean(-1, keepdim=True) + 1e-5)
    return modulate(x, scale, shift)


def check_native_stages(raw, index, incoming, time, layout, names):
    order, positions, lengths = layout
    rows = len(order)
    base, prefix = f"blocks.{index}", f"dit.block{index}"
    joint = rows + 58 * len(lengths)
    native_qkv = names[prefix + ".joint_qkv"][:joint].view(-1, 3, 20, 128)
    cu = names[prefix + ".cu_seqlens"][:len(lengths) + 1]
    outputs = check_outputs(native_qkv, cu, names, order, lengths, prefix, roundoff=8e-6)
    frequencies = raw[base + ".attn.rope.rope.freqs"].bfloat16()
    parts = {}
    for branch, skip in incoming.items():
        params = branch if index < 10 else "all"
        bypass = index == 31 and branch == "txt"
        stream = f"{prefix}.{branch}"
        n = len(skip)
        shift, scale, gate, mlp_shift, mlp_scale, mlp_gate = modulation(raw, base, params, time)
        modulated = normalised_input(skip, shift, scale, bypass)
        assert torch.equal(names[stream + ".modulated"][:n], modulated)
        qkv = F.linear(modulated, raw[f"{base}.attn.proj_qkv.{params}.weight"].bfloat16()).view(n, 3, 20, 128)
        gains = qk_gains(raw, base, params)
        if branch == "vid":
            native = names[stream + ".qkv"][:n].view_as(qkv)
            compare_seeded(stream + " seeded QKV", native, qkv)
            parts[branch], _ = rotary(native[order], positions, gains, frequencies)
            assert torch.equal(names[prefix + ".window_qkv"][:n].view_as(qkv), parts[branch])
        else:
            parts[branch], _ = rotary(qkv, torch.arange(n).repeat(3, 1), gains, frequencies)
            compare_seeded(stream + " seeded rotated QKV", names[stream + ".qkv"][:n].view_as(qkv), parts[branch])
        attended = outputs[branch + ".attended"].reshape(n, 2560)
        out = f"{base}.attn.proj_out.{params}"
        ref_projected = F.linear(attended, raw[out + ".weight"].bfloat16(), raw[out + ".bias"].bfloat16())
        projected = names[stream + ".projected"][:n]
        compare_seeded(stream + " seeded attention projection", projected, ref_projected)
        post = names[stream + ".post_attention"][:n]
        if bypass:
            assert not torch.equal(modulated, modulate(skip, scale, shift))
            assert not torch.equal(post, projected * gate + skip)
            assert torch.equal(post, projected + skip)
            assert torch.equal(names[stream + ".output"][:n], post + post)
            assert not any(key.startswith(stream + ".mlp.") for key in names)
            continue
        assert torch.equal(post, projected * gate + skip)
        x = modulate(post, mlp_scale, mlp_shift)
        assert torch.equal(names[stream + ".mlp.modulated"][:n], x)
        mlp = f"{base}.mlp.{params}"
        up = F.linear(x, raw[mlp + ".proj_in.weight"].bfloat16())
        g = F.linear(x, raw[mlp + ".proj_in_gate.weight"].bfloat16())
        native_g, native_up = names[stream + ".mlp.gate_up"][:n].chunk(2, dim=-1)
        compare_seeded(stream + " seeded mlp up", native_up, up)
        compare_seeded(stream + " seeded mlp gate", native_g, g)
        product = names[stream + ".mlp.product"][:n]
        assert torch.equal(product, F.silu(native_g) * native_up)
        projected = names[stream + ".mlp.projected"][:n]
        down = F.linear(product, raw[mlp + ".proj_out.weight"].bfloat16())
        compare_seeded(stream + " seeded down", projected, down)
        assert torch.equal(names[stream + ".output"][:n], projected * mlp_gate + post)
    rotated_text = names[prefix + ".txt.qkv"][:58].view(-1, 3, 20, 128)
    expected = torch.cat([part for vis in parts["vid"].split(lengths) for part in (vis, rotated_text)])
    assert torch.equal(native_qkv.view(torch.int16), expected.view(torch.int16))


def reference_block(raw, index, incoming, time, layout, names, high_precision, compare_stage=compare, varlen_attention=None):
    order, positions, lengths = layout
    rows = len(order)
    source, prefix = f"blocks.{index}", f"dit.block{index}"
    label = "FP64 attention" if high_precision else "CPU BF16 SDPA"
    packed, gates = {}, {}
    def check(key, description, expected):
        if names is not None:
            actual = names[key][:len(expected)].view_as(expected)
            compare_stage(f"{key.rsplit('.', 1)[0]} {label} reference {description}", actual, expected, 0.004)

    if names is not None:
        assert torch.equal(names[prefix + ".indices"][:rows], order)
        for axis, pos in enumerate(positions):
            assert torch.equal(names[f"{prefix}.window_pos{axis}"][:rows], pos)
    freq = raw[source + ".attn.rope.rope.freqs"].bfloat16()
    for branch in ("vid", "txt"):
        params = branch if index < 10 else "all"
        x = incoming[branch]
        gates[branch] = modulation(raw, source, params, time)
        shift, scale = gates[branch][:2]
        modulated = normalised_input(x, shift, scale, index == 31 and branch == "txt")
        qkv = F.linear(modulated, raw[f"{source}.attn.proj_qkv.{params}.weight"].bfloat16()).view(-1, 3, 20, 128)
        gains = qk_gains(raw, source, params)
        pos = positions if branch == "vid" else torch.arange(58).repeat(3, 1)
        packed[branch], _ = rotary(qkv[order] if branch == "vid" else qkv, pos, gains, freq)
    parts = [torch.cat((vis, packed["txt"])) for vis in packed["vid"].split(lengths)]
    joint = torch.cat(parts)
    expected_cu = torch.tensor([0, *(n + 58 for n in lengths)]).cumsum(0)
    if names is not None:
        assert torch.equal(names[prefix + ".cu_seqlens"][:len(expected_cu)], expected_cu)
    check(prefix + ".joint_qkv", "joint QKV", joint)
    # CPU SDPA rounds its output to BF16 before the per-token text mean and output projections.
    vid_chunks, txt_chunks = [], []
    if varlen_attention is None:
        windows = [attend_window(part, high_precision) for part in parts]
    else:
        offsets = expected_cu.int()
        windows = varlen_attention(*joint.unbind(1), offsets, offsets).split([len(part) for part in parts])
    for attended, visual_length in zip(windows, lengths, strict=True):
        vid_chunks.append(attended[:visual_length])
        txt_chunks.append(attended[visual_length:])
    attended = {"vid": torch.cat(vid_chunks)[order.argsort()].flatten(1),
                "txt": torch.stack(txt_chunks).mean(0).flatten(1)}
    outputs = {}
    for branch in ("vid", "txt"):
        params = branch if index < 10 else "all"
        bypass = index == 31 and branch == "txt"
        att = attended[branch]
        stream = f"{prefix}.{branch}"
        out = f"{source}.attn.proj_out.{params}"
        projected = F.linear(att, raw[out + ".weight"].bfloat16(), raw[out + ".bias"].bfloat16())
        _, _, attn_gate, shift, scale, mlp_gate = gates[branch]
        skip = (projected if bypass else projected * attn_gate) + incoming[branch]
        check(stream + ".post_attention", "attention residual", skip)
        if bypass:
            outputs[branch] = skip + skip
            check(stream + ".output", "output", outputs[branch])
            continue
        mlp_in = modulate(skip, scale, shift)
        mlp = f"{source}.mlp.{params}"
        up = F.linear(mlp_in, raw[mlp + ".proj_in.weight"].bfloat16())
        gate = F.linear(mlp_in, raw[mlp + ".proj_in_gate.weight"].bfloat16())
        product = F.silu(gate) * up
        outputs[branch] = F.linear(product, raw[mlp + ".proj_out.weight"].bfloat16()) * mlp_gate + skip
        check(stream + ".output", "output", outputs[branch])
    return outputs


def check(build, input_build, attention_build, input_source, residual_source, mlp_source, block1, golden):
    assert digest(block1) == SHARD_SHA256[1]
    assert digest(golden) == "6b1f3879827333c7d1ac6ce29726b14ecfa895a65379c852cce354eb4ce378e2"
    assert digest(attention_build / "residual.safetensors") == "931ba754834da692396e2eb57b98da8cbd35940b4fab82bc002ec1a71b28ec06"
    saved, original = load_file(golden), load_file(attention_build / "residual.safetensors")
    library = ctypes.CDLL(str((attention_build / "libmmrope_ref.so").resolve()))
    raw = [load_file(input_source) | load_file(residual_source) | load_file(mlp_source), load_file(block1)]
    ref_time = reference_timestep(raw[0])
    weights = {}
    with ExitStack() as stack:
        def open_shard(path):
            return stack.enter_context(safe_open(path, framework="pt", device="cpu"))

        source0, residual0, mlp0 = (open_shard(p) for p in (input_source, residual_source, mlp_source))
        source1 = open_shard(block1)
        time = timestep(source0)
        for index, (q, r, m) in enumerate(((source0, residual0, mlp0), (source1, source1, source1))):
            weights.update(block_weights(index, time, q, r, m))
    convert_patch(input_source, build / "patch.safetensors")
    for height, width, boundaries in ((2, 29, (([0, 2], [0, 29]), ([0, 2], [0, 29]))),
                                      (19, 29, (([0, 17, 19], [0, 25, 29]), ([0, 8, 19], [0, 12, 29])))):
        initial = {"vid": original["vid.hidden"], "txt": original["txt.hidden"]}
        if height == 19:
            rng = torch.Generator().manual_seed(2026)
            noise, lq = torch.randn(2, 1, 2 * height, 2 * width, 16, generator=rng, dtype=torch.bfloat16)
            _, initial["vid"] = project_patches(input_build / "trace", input_build / "patch_input.so", library,
                                                load_file(build / "patch.safetensors"), noise, 0.9152 * lq)
        inputs = {"dit.hidden": initial["vid"], "dit.txt_hidden": initial["txt"]}
        layouts = [geometry(y, x) for y, x in boundaries]
        print(f"{height}x{width} regular then shifted windows: {[v[2] for v in layouts]}", flush=True)
        names = trace_blocks(build / "trace", build / "block.so", library, weights, inputs, layouts, 0, height, width)
        if height == 2:
            for branch in ("vid", "txt"):
                assert torch.equal(names[f"dit.block0.{branch}.output"][:58].view(torch.int16),
                                   saved[branch + ".hidden"].view(torch.int16))
        native_input = initial
        continuous = [initial, initial]
        for i, layout in enumerate(layouts):
            check_native_stages(raw[i], i, native_input, ref_time, layout, names)
            native_input = {b: names[f"dit.block{i}.{b}.output"][:len(initial[b])] for b in ("vid", "txt")}
            continuous = [reference_block(raw[i], i, state, ref_time, layout, names, high_precision)
                          for high_precision, state in zip((False, True), continuous, strict=True)]
        result = {b + ".hidden": names[f"dit.block1.{b}.output"][:len(initial[b])] for b in ("vid", "txt")}
        if height == 2:
            block1_weights = {k: v for k, v in weights.items() if k.startswith("dit.block1.")}
            actual = trace_blocks(build / "trace", build / "block.so", library, block1_weights,
                                  {"dit.hidden": saved["vid.hidden"], "dit.txt_hidden": saved["txt.hidden"]},
                                  layouts[1:], 1, height, width)
            for b in ("vid", "txt"):
                assert torch.equal(actual[f"dit.block1.{b}.output"][:58], result[b + ".hidden"])
        with (build / f"block1_{height}x{width}.safetensors").open("xb") as f:
            f.write(save(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "input_build", "attention_build", "input_source", "residual_source", "mlp_source", "block1", "golden"):
        p.add_argument(name, type=Path)
    check(**vars(p.parse_args()))
