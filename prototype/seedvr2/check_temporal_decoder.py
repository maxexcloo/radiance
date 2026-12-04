"""Compare fresh scaled latent clips to the s8/t4 decoder using the pinned FP16 weights."""
import argparse
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from prototype.seedvr2.check_vae_encoder import attention, compare
from prototype.seedvr2.check_vae_roundtrip import rgb8
from prototype.seedvr2.check_vae_stem import causal_conv, rounded_params
from prototype.seedvr2.prepare_vae_stem import SCALING_FACTOR


def reference(file, latent, dtype):
    def conv(x, key):
        return causal_conv(x, *rounded_params(file, key, dtype)).to(dtype)

    def linear(x, key):
        return F.conv3d(x[None].float(), *rounded_params(file, key, dtype))[0].to(dtype)

    def norm_silu(x, key):
        # causal_norm_wrapper flattens batch and time, preserving a spatial GroupNorm per frame.
        norm = F.group_norm(x.transpose(0, 1).float(), 32, *rounded_params(file, key, dtype), eps=1e-6)
        return F.silu(norm.to(dtype).float()).to(dtype).transpose(0, 1)

    def residual(x, prefix):
        skip = x
        x = conv(norm_silu(x, prefix + ".norm1"), prefix + ".conv1")
        x = conv(norm_silu(x, prefix + ".norm2"), prefix + ".conv2")
        if skip.shape[0] != x.shape[0]:
            skip = linear(skip, prefix + ".conv_shortcut")
        return x + skip

    def upsample(x, prefix, st):
        c, frames, h, w = x.shape
        packed = linear(x, prefix + ".upscale_conv").reshape(2, 2, st, c, frames, h, w)
        expanded = packed.permute(3, 4, 2, 5, 0, 6, 1).reshape(c, frames * st, 2 * h, 2 * w)
        if st == 2:
            expanded = torch.cat((expanded[:, :1], expanded[:, 2:]), dim=1)
        return conv(expanded, prefix + ".conv")

    x = (latent.float() / SCALING_FACTOR).to(dtype).permute(3, 0, 1, 2)
    x = conv(x, "decoder.conv_in")
    x = residual(x, "decoder.mid_block.resnets.0")
    x = torch.stack([attention(file, frame, "decoder.mid_block.attentions.0") for frame in x.unbind(1)], 1)
    x = residual(x, "decoder.mid_block.resnets.1")
    level_one = None
    for level in range(4):
        prefix = f"decoder.up_blocks.{level}"
        for block in range(3):
            x = residual(x, f"{prefix}.resnets.{block}")
        if level < 3:
            x = upsample(x, prefix + ".upsamplers.0", 2 if level < 2 else 1)
        if level == 1:
            level_one = x.permute(1, 2, 3, 0)
    x = conv(norm_silu(x, "decoder.conv_norm_out"), "decoder.conv_out")
    return level_one, x.permute(1, 2, 3, 0)


def check(source, host, model, home, fixture):
    latent = torch.randn(3, 2, 2, 16, generator=torch.Generator().manual_seed(487))
    latent = (latent + torch.tensor([0, 1, -0.75])[:, None, None, None]).bfloat16()
    (fixture / "latent.bf16").write_bytes(latent.view(torch.int16).numpy().tobytes())
    subprocess.run([host, model, home, fixture, "--temporal-decoder"], check=True)
    def read(name, dtype, shape):
        return torch.frombuffer(bytearray((fixture / name).read_bytes()), dtype=dtype).reshape(shape)

    full = level_one = None
    for frames in (3, 2, 1):
        # Two initial temporal expansions keep 4*(T-1)+1 frames.
        shape = (4 * (frames - 1) + 1, 16, 16, 3)
        actual = read(f"decoded-{frames}.bf16", torch.bfloat16, shape)
        pixels = read(f"decoded-{frames}.rgb", torch.uint8, shape)
        features = read(f"level-one-{frames}.bf16", torch.bfloat16, (shape[0], 8, 8, 512))
        assert torch.equal(pixels, rgb8(actual))
        if full is None:
            full, level_one = actual, features
        else:
            assert torch.equal(actual, full[:len(actual)])
            assert torch.equal(features, level_one[:len(features)])
            print(f"{len(actual)}-frame fresh prefixes match exactly at level one and RGB")
        print(f"{frames} latent frames -> {len(actual)} RGB frames with {pixels.numel()} exact RGB8 conversions")
    with safe_open(source, framework="pt", device="cpu") as file:
        for dtype in (torch.bfloat16, torch.float16):
            expected_features, expected = reference(file, latent, dtype)
            compare(f"level one after temporal upsampling vs {dtype}", level_one, expected_features, 0.012)
            compare(f"9-frame RGB vs {dtype}", full, expected, 0.012)
            error = (rgb8(full).float() - rgb8(expected).float()).abs()
            print(f"9-frame {dtype} RGB8 MAE {error.mean():.6g}, max {error.max():.0f}")
            assert error.mean() < 0.8 and error.max() <= 9


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("host", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("home")
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    check(args.source, args.host, args.model, args.home, args.fixture)
