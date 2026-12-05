"""Extract the SeedVR2 3B input projection for Radiance s2d3d and gemm_nt_bias.

Source: numz/SeedVR2_comfyUI, seedvr2_ema_3b_fp8_e4m3fn.safetensors,
SHA-256 3bf1e43ebedd570e7e7a0b1b60d6a02e105978f505c8128a241cde99a8240cff.
Both projection tensors in this release contain unscaled E4M3FN values.
"""
import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save


def convert(source, output):
    with safe_open(source, framework="pt", device="cpu") as checkpoint:
        weight = checkpoint.get_tensor("vid_in.proj.weight")
        bias = checkpoint.get_tensor("vid_in.proj.bias")
    if weight.shape != (2560, 132) or bias.shape != (2560,):
        raise ValueError("expected the 3B input projection [2560, 4 × 33] and bias [2560]")
    if weight.dtype != torch.float8_e4m3fn or bias.dtype != torch.float8_e4m3fn:
        raise ValueError("expected the SeedVR2 3B E4M3FN checkpoint")

    # NaPatchIn flattens [dy, dx, channel]. Radiance s2d3d flattens [channel, dy, dx].
    weight = weight.reshape(2560, 4, 33).transpose(1, 2).reshape(2560, 132)
    shard = save({
        "dit.input_projection.weight": weight.bfloat16(),
        "dit.input_projection.bias": bias.bfloat16(),
    })
    with output.open("xb") as file:
        file.write(shard)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="new BF16 safetensors shard")
    args = parser.parse_args()
    convert(args.source, args.output)
