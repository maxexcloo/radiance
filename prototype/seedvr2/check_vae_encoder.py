"""Replay the s8 still encoder and feed its posterior mode to the native 3B input projection."""
import argparse
import ctypes as c
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from prototype.seedvr2.check_patch_input import (
    launch,
    replay_ops,
    resolve_params,
)
from prototype.seedvr2.check_vae_stem import causal_conv, rounded_params
from prototype.seedvr2.prepare_vae_stem import SCALING_FACTOR


class IssueRows:
    """Check issue order and active spatial extents independently of the declarations."""

    def __init__(self, rows):
        layer = ["group_norm", "silu", "conv3d_ndhwc"]
        stages = [(["cast", "fill", "conv3d_ndhwc"], rows)]
        for i in range(4):
            if i in (1, 2):
                stages.append((["gemm_nt_bias"], rows))
            stages.append((layer * 4, rows))
            if i < 3:
                rows //= 4
                stages.append((["conv3d_ndhwc" if i else "conv2d_nhwc"], rows))
        attention = ["group_norm", "gemm_nt_bias", "gemm_nt_bias", "gemm_nt_bias",
                     "attn_dense", "gemm_nt_bias", "add"]
        stages.append((layer * 2 + attention + layer * 3 + ["scale"], rows))
        stages.extend([(["cast", "cast", "fill"], rows), (["s2d3d", "gemm_nt_bias"], rows // 4)])
        self.schedule = [(name, size) for ops, size in stages for name in ops]
        self.pending = iter(self.schedule)

    def __getitem__(self, name):
        expected, rows = next(self.pending)
        assert name == expected
        return rows, 3 * rows // 2


def compare(name, actual, expected, max_relative_rms):
    assert actual.shape == expected.shape
    diff = actual.float() - expected.float()
    rmse = diff.square().mean().sqrt()
    relative = rmse / expected.float().square().mean().sqrt()
    print(f"{name} {tuple(expected.shape)} RMSE {rmse:.6g}, relative RMS {relative:.6g}, max {diff.abs().max():.6g}")
    assert float(relative) < max_relative_rms


def native_frame(names, name, h, w):
    return names[f"vae.{name}"][:h * w].view(h, w, -1).permute(2, 0, 1)


def norm_silu(file, prefix, x):
    frames = x[None] if x.ndim == 3 else x.transpose(0, 1)
    norm = F.group_norm(frames.float(), 32, *rounded_params(file, prefix, x.dtype), eps=1e-6)
    act = F.silu(norm.to(x.dtype).float()).to(x.dtype)
    return act[0] if x.ndim == 3 else act.transpose(0, 1)


def residual(file, prefix, x):
    dtype = x.dtype
    still = x.ndim == 3
    if still:
        x = x[:, None]
    skip = x
    if file.get_slice(f"{prefix}.conv1.weight").get_shape()[0] != x.shape[0]:
        weight, bias = rounded_params(file, f"{prefix}.conv_shortcut", dtype)
        skip = F.conv3d(x[None].float(), weight, bias)[0].to(dtype)
    for i in (1, 2):
        activated = norm_silu(file, f"{prefix}.norm{i}", x)
        x = causal_conv(activated, *rounded_params(file, f"{prefix}.conv{i}", dtype)).to(dtype)
    x = x + skip
    return x[:, 0] if still else x


def downsample(clip, dw, db):
    dtype = clip.dtype
    temporal = dw.shape[2] == 3
    if temporal:
        clip = torch.cat([clip[:, :1].expand(-1, 2, -1, -1), clip], 1)
    return F.conv3d(F.pad(clip.float()[None], (0, 1, 0, 1)), dw, db,
                    stride=(2 if temporal else 1, 2, 2))[0].to(dtype)


def check_stride(library, params, weights, prefix, frame, dw, db, cap):
    # Three distinguishable frames produce two outputs with replicated left history and no lookahead.
    first = frame[:, :4, :4]
    clip = torch.stack([first, -first, first.flip(-1)], 1)
    ref = downsample(clip, dw, db)
    assert ref.shape[1:] == (2, 2, 2)
    actual = torch.empty(8, first.shape[0], dtype=torch.bfloat16)
    x = clip.permute(1, 2, 3, 0).reshape(-1, first.shape[0]).contiguous()
    grid = torch.tensor([3, 4, 4], dtype=torch.int32)
    launch(library, "conv3d_ndhwc", [x, weights[f"vae.{prefix}.weight"], weights[f"vae.{prefix}.bias"],
           grid, None, actual], resolve_params(params, 8, cap))
    compare(prefix + " three-frame stride", actual, ref.permute(1, 2, 3, 0).reshape_as(actual), 0.0005)


def attention(file, x, prefix="encoder.mid_block.attentions.0"):
    dtype = x.dtype
    ch, h, w = x.shape
    norm = F.group_norm(x[None].float(), 32, *rounded_params(file, f"{prefix}.group_norm", dtype), eps=1e-6)
    seq = norm.to(dtype).flatten(2).transpose(1, 2).float()
    q, k, v = [F.linear(seq, *rounded_params(file, f"{prefix}.to_{key}", dtype)).to(dtype).float()
               for key in ("q", "k", "v")]
    attended = F.scaled_dot_product_attention(q, k, v).to(dtype)
    out = F.linear(attended.float(), *rounded_params(file, f"{prefix}.to_out.0", dtype)).to(dtype)
    return x + out.transpose(1, 2).reshape(ch, h, w)


def moments_out(file, x):
    dtype = x.dtype
    act = norm_silu(file, "encoder.conv_norm_out", x)
    clip = act[:, None] if x.ndim == 3 else act
    moments = causal_conv(clip, *rounded_params(file, "encoder.conv_out", dtype)).to(dtype)
    return moments[:, 0] if x.ndim == 3 else moments


def reference_latent(file, image, dtype):
    clip = image[:, None] if image.ndim == 3 else image
    x = causal_conv(clip.to(dtype), *rounded_params(file, "encoder.conv_in", dtype)).to(dtype)
    for level in range(4):
        prefix = f"encoder.down_blocks.{level}"
        for block in range(2):
            x = residual(file, f"{prefix}.resnets.{block}", x)
        if level < 3:
            x = downsample(x, *rounded_params(file, f"{prefix}.downsamplers.0.conv", dtype))
    x = residual(file, "encoder.mid_block.resnets.0", x)
    x = torch.stack([attention(file, frame) for frame in x.unbind(1)], dim=1)
    x = residual(file, "encoder.mid_block.resnets.1", x)
    return (moments_out(file, x)[:16].float() * SCALING_FACTOR).to(dtype).permute(1, 2, 3, 0)


def check(source, shard, libref, trace, encoder, projection_shard, projection_source, fixture_dir=None):
    generator = torch.Generator().manual_seed(2026)
    rgb = torch.randint(256, (3, 13, 29), generator=generator).float() / 255
    normalised = (F.pad(rgb, (0, 3, 0, 3)) - 0.5) / 0.5
    image = normalised.bfloat16()
    h, w = image.shape[-2:]
    lines = subprocess.check_output([trace, encoder, "--encode-denoise", "3", "2", str(h), str(w)], text=True).splitlines()
    for mode, cap, reason in (("--encode", 1, "within capacity"), ("--denoise", 3, "matching encoded tile")):
        rejected = subprocess.run([trace, encoder, mode, str(cap), "2", str(h), str(w)],
                                  check=False, capture_output=True, text=True)
        assert rejected.returncode and reason in rejected.stderr
        assert "issue\t" not in rejected.stdout and "upload\t" not in rejected.stdout
    library = c.CDLL(str(libref.resolve()))
    weights = load_file(shard)
    weights.update(load_file(projection_shard))
    noise = torch.randn((1, h // 8, w // 8, 16), generator=generator).bfloat16()
    schedule = IssueRows(h * w)
    pixels = image.permute(1, 2, 0).reshape(-1, 3).contiguous()
    names, issues = replay_ops(lines, library, weights, {"dit.x_t": noise.view(-1, 16)}, schedule, pixels)
    assert issues == [name for name, _ in schedule.schedule]
    stride_ops = [line.split("\t")[3:] for line in lines if line.startswith("op\t") and "stride_t=2" in line]
    assert len(stride_ops) == 2
    with safe_open(source, framework="pt", device="cpu") as file:
        x = causal_conv(image[:, None], *rounded_params(file, "encoder.conv_in"))[:, 0].bfloat16()
        previous = native_frame(names, "encoder.stem", h, w)
        for i, ch in enumerate((128, 256, 512, 512)):
            scope = f"encoder.down_blocks.{i}"
            if i:
                assert names[f"vae.{scope}.grid"].tolist() == [1, h, w]
            for j in range(2):
                prefix = f"{scope}.resnets.{j}"
                if i in (1, 2) and j == 0:
                    sw, sb = rounded_params(file, f"{prefix}.conv_shortcut")
                    isolated_skip = F.conv2d(previous[None].float(), sw[:, :, 0], sb)[0].bfloat16()
                    compare(prefix + " projected skip", native_frame(names, prefix + ".skip", h, w), isolated_skip, 0.0005)
                x = residual(file, prefix, x)
                actual = native_frame(names, prefix + ".out2", h, w)
                compare(prefix + " local", actual, residual(file, prefix, previous), 0.0015)
                compare(prefix, actual, x, 0.008)
                previous = actual
            if i < 3:
                prefix = f"{scope}.downsamplers.0.conv"
                dw, db = rounded_params(file, prefix)
                if i:
                    check_stride(library, stride_ops[i - 1], weights, prefix, previous, dw, db, 3 * h * w // 8)
                x = downsample(x[:, None], dw, db)[:, 0]
                isolated = downsample(previous[:, None], dw, db)[:, 0]
                h, w = h // 2, w // 2
                assert x.shape == (ch, h, w)
                previous = native_frame(names, scope + ".downsampled", h, w)
                compare(prefix + " local", previous, isolated, 0.0005)
                compare(prefix, previous, x, 0.008)
        prefix = "encoder.mid_block.resnets.0"
        x = residual(file, prefix, x)
        actual = native_frame(names, prefix + ".out2", h, w)
        compare(prefix, actual, x, 0.008)
        x = attention(file, x)
        prefix = "encoder.mid_block.resnets.1"
        # Compare at the next layer's activation to isolate attention from the large residual skip.
        local_act = norm_silu(file, prefix + ".norm1", attention(file, actual))
        compare("mid attention into norm/SiLU", native_frame(names, prefix + ".act1", h, w), local_act, 0.0015)
        x = residual(file, prefix, x)
        compare(prefix, native_frame(names, prefix + ".out2", h, w), x, 0.008)
        moments = moments_out(file, x)
        fp16 = reference_latent(file, normalised, torch.float16)
        actual_moments = native_frame(names, "encoder.moments", h, w)
        compare("moments", actual_moments, moments, 0.008)

    expected = (moments[:16].float() * 0.9152).bfloat16().permute(1, 2, 0)[None]
    assert names["dit.encoded_lq"][h * w:].count_nonzero() == 0
    encoded = names["dit.encoded_lq"][:h * w].view(1, h, w, 16)
    compare("original FP16 encoder vs native BF16 mode", encoded, fp16, 0.012)
    compare("scaled posterior mode", encoded, expected, 0.008)
    torch.testing.assert_close(encoded[0], (actual_moments[:16].float() * 0.9152).bfloat16().permute(1, 2, 0),
                               atol=0, rtol=0)
    conditioned = names["dit.input_latent"][:h * w]
    assert names["dit.hidden"][h * w // 4:].count_nonzero() == 0
    projected = names["dit.hidden"][:h * w // 4]
    channels = torch.cat([noise, encoded, torch.ones_like(encoded[..., :1])], dim=-1)
    torch.testing.assert_close(conditioned, channels.view(-1, 33), atol=0, rtol=0)
    with safe_open(projection_source, framework="pt", device="cpu") as file:
        pw = file.get_tensor("vid_in.proj.weight").float()
        pb = file.get_tensor("vid_in.proj.bias").float()

    def project(inputs):
        patches = inputs.view(h // 2, 2, w // 2, 2, 33).permute(0, 2, 1, 3, 4).reshape(-1, 132)
        return F.linear(patches.float(), pw, pb).bfloat16()

    torch.testing.assert_close(projected, project(channels), rtol=0, atol=0)
    reference_inputs = torch.cat([noise, expected, torch.ones_like(expected[..., :1])], dim=-1)
    compare("RGB through 3B input projection", projected, project(reference_inputs), 0.008)
    if fixture_dir:
        for name, tensor in (("rgb", pixels), ("noise", noise), ("encoded", encoded), ("projected", projected)):
            (fixture_dir / f"{name}.bf16").write_bytes(tensor.contiguous().view(torch.uint16).numpy().tobytes())
    print(f"{encoded.numel()} encoder latent values fed to conditioning and {projected.numel()} projected values checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "shard", "libref", "trace", "encoder", "projection_shard", "projection_source"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fixture-dir", type=Path, help="write BF16 inputs and outputs for offline runtime comparison")
    check(**vars(parser.parse_args()))
