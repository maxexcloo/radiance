"""Extract the input convolution from the pinned SeedVR2 ema_vae_fp16.safetensors.

Source SHA-256 20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1.
"""
import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save


def convert(source, output):
    with safe_open(source, framework="pt", device="cpu") as file:
        w = file.get_tensor("encoder.conv_in.weight")
        b = file.get_tensor("encoder.conv_in.bias")
    if w.shape != (128, 3, 3, 3, 3) or b.shape != (128,) or w.dtype != b.dtype or w.dtype != torch.float16:
        raise ValueError("expected the FP16 s8 VAE encoder RGB input convolution")
    # gfx1201's replicated-causal convolution loads eight BF16 channels at a time.
    padded = torch.zeros(128, 8, 3, 3, 3, dtype=torch.bfloat16)
    padded[:, :3] = w
    shard = save({"vae.encoder.conv_in.weight": padded, "vae.encoder.conv_in.bias": b.bfloat16()})
    with output.open("xb") as file:
        file.write(shard)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.source, args.output)
