"""Run with python -m prototype.seedvr2.check_vae_stem SOURCE SHARD LIBREF TRACE PLUGIN."""
import argparse
import ctypes as c
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from prototype.seedvr2.check_patch_input import launch, replay_ops, resolve_params


def check(source, shard, libref, trace, plugin):
    # Post-resize RGB with black right/bottom DivisiblePad, then Normalize(0.5, 0.5).
    rng = torch.Generator().manual_seed(2026)
    rgb = torch.randint(256, (3, 13, 29), generator=rng).float() / 255
    image = ((F.pad(rgb, (0, 3, 0, 3)) - 0.5) / 0.5).bfloat16()
    height, width = image.shape[-2:]
    rows = height * width
    pixels = image.permute(1, 2, 0).reshape(rows, 3).contiguous()
    ops = ["cast", "fill", "conv3d_ndhwc"]
    lines = subprocess.check_output(
        [trace, plugin, "--encode", "2", "2", str(height), str(width)], text=True
    ).splitlines()
    # One frame alone cannot distinguish causal head replication from symmetric replication.
    conv, = [line for line in lines if line.startswith("op\t") and "\tconv3d_ndhwc\t" in line]
    assert "tpad=causal" in conv.split("\t")
    library = c.CDLL(str(libref.resolve()))
    inputs = {"vae.padded_rgb": torch.full((rows, 8), float("nan"), dtype=torch.bfloat16)}
    weights = load_file(shard)
    names, issued = replay_ops(lines, library, weights, inputs,
                               dict.fromkeys(ops, (rows, rows)), pixels)
    assert issued == ops and names["vae.pixel_grid"].tolist() == [1, height, width]
    actual = names["vae.encoder.stem"].reshape(height, width, 128).permute(2, 0, 1)

    with safe_open(source, framework="pt", device="cpu") as file:
        weight = file.get_tensor("encoder.conv_in.weight").float()
        bias = file.get_tensor("encoder.conv_in.bias").float()
    # The reference extends the beginning by two copies of frame zero. Conv3d itself
    # has no temporal padding, unit stride and one zero pixel on each spatial side.
    def reference(clip, w, b):
        extended = torch.cat([clip[:, :1].expand(-1, 2, -1, -1), clip], dim=1)
        return F.conv3d(extended.float()[None], w, b, padding=(0, 1, 1))[0]

    rounded_w, rounded_b = weight.bfloat16().float(), bias.bfloat16().float()
    expected = reference(image[:, None], rounded_w, rounded_b)[:, 0].bfloat16()
    assert torch.all((actual == expected) | (actual == torch.nextafter(expected, actual)))
    delta = actual.float() - reference(image[:, None], weight, bias)[:, 0]
    assert delta.abs().max() < 0.02 and delta.square().mean().sqrt() < 0.002
    print(f"{actual.numel()} still stem values checked; one-BF16-step differences vs FP32: "
          f"{(actual != expected).sum().item()}; original FP16 weights vs BF16 stem: "
          f"max {delta.abs().max().item():.6g}, RMSE {delta.square().mean().sqrt().item():.6g}")

    # Probe the issued convolution independently of the still-only media pass.
    first = image[:, :3, :5]
    clip = torch.stack([first, -first, first.flip(-1)], dim=1)
    grid = torch.tensor(clip.shape[1:], dtype=torch.int32)
    voxels = clip.numel() // 3
    packed = torch.zeros(voxels, 8, dtype=torch.bfloat16)
    packed[:, :3] = clip.permute(1, 2, 3, 0).reshape(-1, 3)
    result = torch.empty(voxels, 128, dtype=torch.bfloat16)
    launch(library, "conv3d_ndhwc", [packed, weights["vae.encoder.conv_in.weight"],
           weights["vae.encoder.conv_in.bias"], grid, None, result],
           resolve_params(conv.split("\t")[3:], voxels, rows))
    target = reference(clip, rounded_w, rounded_b).permute(1, 2, 3, 0).reshape_as(result).bfloat16()
    assert torch.all((result == target) | (result == torch.nextafter(target, result)))
    print(f"{result.numel()} three-frame convolution values checked; one-BF16-step differences: "
          f"{(result != target).sum().item()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "shard", "libref", "trace", "plugin"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    check(args.source, args.shard, args.libref, args.trace, args.plugin)
