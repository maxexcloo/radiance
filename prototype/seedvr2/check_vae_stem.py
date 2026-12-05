"""Run with python -m prototype.seedvr2.check_vae_stem SOURCE SHARD LIBREF TRACE PLUGIN [--level0]."""
import argparse
import ctypes as c
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from prototype.seedvr2.check_patch_input import launch, replay_ops, resolve_params


def causal_conv(clip, weight, bias):
    extended = torch.cat([clip[:, :1].expand(-1, 2, -1, -1), clip], dim=1)
    return F.conv3d(extended.float()[None], weight, bias, padding=(0, 1, 1))[0]


def rounded_params(file, prefix, dtype=torch.bfloat16):
    return [file.get_tensor(f"{prefix}.{key}").to(dtype).float() for key in ("weight", "bias")]


def check_level(source, names, stem):
    height, width = stem.shape[-2:]
    hidden = stem
    with safe_open(source, framework="pt", device="cpu") as file:
        for block in range(2):
            skip = hidden
            prefix = f"encoder.down_blocks.0.resnets.{block}"
            for layer in (1, 2):
                norm = F.group_norm(hidden[None].float(), 32, *rounded_params(file, f"{prefix}.norm{layer}"),
                                    eps=1e-6)
                act = F.silu(norm.bfloat16().float()).bfloat16()[0]
                hidden = causal_conv(act[:, None], *rounded_params(file, f"{prefix}.conv{layer}"))[:, 0].bfloat16()
                if layer == 2:
                    hidden = skip + hidden
                result = names[f"vae.{prefix}.out{layer}"].view(height, width, 128).permute(2, 0, 1)
                error = result.float() - hidden.float()
                rmse = error.square().mean().sqrt().item()
                print(f"{prefix} layer {layer}: max {error.abs().max().item():.6g}, RMSE {rmse:.6g}")
                assert rmse < 0.002 and error.abs().max() <= 0.0625

        dw, db = rounded_params(file, "encoder.down_blocks.0.downsamplers.0.conv")

    def downsample(frame):
        # The checkpoint retains time, pads only the right/bottom edges, and strides over space.
        return F.conv3d(F.pad(frame[None, :, None].float(), (0, 1, 0, 1)),
                        dw, db, stride=(1, 2, 2)).bfloat16()

    expected = downsample(hidden)
    assert expected.shape == (1, 128, 1, height // 2, width // 2)
    output = names["vae.encoder.down_blocks.0.downsampled"].view(height // 2, width // 2, 128)
    output = output.permute(2, 0, 1)[None, :, None]
    error = output.float() - expected.float()
    rmse = error.square().mean().sqrt().item()
    print(f"downsample {tuple(expected.shape)}: max {error.abs().max().item():.6g}, RMSE {rmse:.6g}")
    assert rmse < 0.004 and error.abs().max() <= 0.0625
    # Isolate the downsample from BF16 rounding differences accumulated in the preceding block.
    isolated = downsample(result)
    assert (output == isolated).float().mean() > 0.999
    torch.testing.assert_close(output, isolated, rtol=0.008, atol=0.0001)


def check(source, shard, libref, trace, plugin, level0=False):
    # Post-resize RGB with black right/bottom DivisiblePad, then Normalize(0.5, 0.5).
    rng = torch.Generator().manual_seed(2026)
    rgb = torch.randint(256, (3, 13, 29), generator=rng).float() / 255
    image = ((F.pad(rgb, (0, 3, 0, 3)) - 0.5) / 0.5).bfloat16()
    height, width = image.shape[-2:]
    rows = height * width
    pixels = image.permute(1, 2, 0).reshape(rows, 3).contiguous()
    ops = ["cast", "fill", "conv3d_ndhwc"]
    if level0:
        ops += ["group_norm", "silu", "conv3d_ndhwc"] * 4 + ["conv2d_nhwc"]
    lines = subprocess.check_output(
        [trace, plugin, "--encode", "2", "2", str(height), str(width)], text=True
    ).splitlines()
    if level0:
        rejected = subprocess.run([trace, plugin, "--encode", "1", "2", str(height), str(width)],
                                  check=False, capture_output=True, text=True)
        assert rejected.returncode != 0 and "within capacity" in rejected.stderr
        assert "issue\t" not in rejected.stdout and "upload\t" not in rejected.stdout
    # One frame alone cannot distinguish causal head replication from symmetric replication.
    convs = [line for line in lines if line.startswith("op\t") and "\tconv3d_ndhwc\t" in line]
    assert all("tpad=causal" in conv.split("\t") for conv in convs)
    conv = convs[0]
    library = c.CDLL(str(libref.resolve()))
    inputs = {"vae.padded_rgb": torch.full((rows, 8), float("nan"), dtype=torch.bfloat16)}
    weights = load_file(shard)
    limits = dict.fromkeys(ops, (rows, rows))
    limits["conv2d_nhwc"] = (rows // 4, rows // 4)
    names, issued = replay_ops(lines, library, weights, inputs, limits, pixels)
    assert issued == ops and names["vae.pixel_grid"].tolist() == [1, height, width]
    actual = names["vae.encoder.stem"].reshape(height, width, 128).permute(2, 0, 1)

    with safe_open(source, framework="pt", device="cpu") as file:
        weight = file.get_tensor("encoder.conv_in.weight").float()
        bias = file.get_tensor("encoder.conv_in.bias").float()
    rounded_w, rounded_b = weight.bfloat16().float(), bias.bfloat16().float()
    expected = causal_conv(image[:, None], rounded_w, rounded_b)[:, 0].bfloat16()
    assert torch.all((actual == expected) | (actual == torch.nextafter(expected, actual)))
    delta = actual.float() - causal_conv(image[:, None], weight, bias)[:, 0]
    assert delta.abs().max() < 0.02 and delta.square().mean().sqrt() < 0.002
    print(f"{actual.numel()} still stem values checked; one-BF16-step differences vs FP32: "
          f"{(actual != expected).sum().item()}; original FP16 weights vs BF16 stem: "
          f"max {delta.abs().max().item():.6g}, RMSE {delta.square().mean().sqrt().item():.6g}")

    if level0:
        check_level(source, names, expected)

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
    target = causal_conv(clip, rounded_w, rounded_b).permute(1, 2, 3, 0).reshape_as(result).bfloat16()
    assert torch.all((result == target) | (result == torch.nextafter(target, result)))
    print(f"{result.numel()} three-frame convolution values checked; one-BF16-step differences: "
          f"{(result != target).sum().item()}")

    if level0:
        # Exercise the first residual's second temporal kernel on distinct frames with a skip.
        # The still-only plugin issued the same declaration above.
        prefix = "encoder.down_blocks.0.resnets.0.conv2"
        with safe_open(source, framework="pt", device="cpu") as file:
            w, b = rounded_params(file, prefix)
        skip = result.flip(0)
        activation = result.view(*grid.tolist(), 128).permute(3, 0, 1, 2)
        target = causal_conv(activation, w, b).permute(1, 2, 3, 0).reshape_as(result).bfloat16() + skip
        probe = torch.empty_like(result)
        launch(library, "conv3d_ndhwc", [result, weights[f"vae.{prefix}.weight"],
               weights[f"vae.{prefix}.bias"], grid, skip, probe],
               resolve_params(convs[2].split("\t")[3:], voxels, rows))
        torch.testing.assert_close(probe, target, atol=0.008, rtol=0.008)
        assert (probe == target).float().mean() > 0.999
        print(f"{probe.numel()} three-frame residual convolution and skip values checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "shard", "libref", "trace", "plugin"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--level0", action="store_true")
    args = parser.parse_args()
    check(args.source, args.shard, args.libref, args.trace, args.plugin, args.level0)
