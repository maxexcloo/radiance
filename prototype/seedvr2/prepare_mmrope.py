"""Prepare block-zero Q/K gains and a still-image rotary table from the pinned 3B checkpoint."""
import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save


def convert(source, output):
    with safe_open(source, framework="pt", device="cpu") as checkpoint:
        def weight(name, count):
            value = checkpoint.get_tensor("blocks.0.attn." + name)
            if value.dtype != torch.float8_e4m3fn or value.shape != (count,):
                raise ValueError(f"expected E4M3FN {name} with {count} elements")
            return value.bfloat16()

        # rotary-embedding-torch 0.5.3 rounds the product in the ladder dtype. For [H,L,D]
        # input apply_rotary_emb casts the resulting angles to Q/K.float() before sin and cos.
        angles = (torch.arange(128).bfloat16()[:, None] * weight("rope.rope.freqs", 21)).float()
        tensors = {"dit.block0.rotary_coefficients": torch.cat((angles.cos(), angles.sin()), dim=1)}
        for stream in ("vid", "txt"):
            gains = [weight(f"norm_{part}.{stream}.weight", 128).repeat(20) for part in ("q", "k")]
            tensors[f"dit.block0.{stream}.qk_gain"] = torch.cat(gains)
    with output.open("xb") as file:
        file.write(save(tensors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    convert(**vars(parser.parse_args()))
