"""Prepare block-zero Q/K gains and a still-image rotary table from the pinned 3B checkpoint."""
import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save

from prototype.seedvr2.block_schema import parameter_streams
from prototype.seedvr2.prepare_block0_input import weight


def rotary_weights(checkpoint, index):
    # rotary-embedding-torch 0.5.3 rounds the product in the ladder dtype. For [H,L,D]
    # input apply_rotary_emb casts the resulting angles to Q/K.float() before sin and cos.
    prefix = f"blocks.{index}.attn"
    freqs = weight(checkpoint, prefix + ".rope.rope.freqs", (21,))
    angles = (torch.arange(128).bfloat16()[:, None] * freqs).float()
    tensors = {f"dit.block{index}.rotary_coefficients": torch.cat((angles.cos(), angles.sin()), dim=1)}
    for stream in parameter_streams(index):
        gains = [weight(checkpoint, f"{prefix}.norm_{part}.{stream}.weight", (128,)).repeat(20) for part in ("q", "k")]
        tensors[f"dit.block{index}.{stream}.qk_gain"] = torch.cat(gains)
    return tensors


def convert(source, output):
    with safe_open(source, framework="pt", device="cpu") as checkpoint:
        tensors = rotary_weights(checkpoint, 0)
    with output.open("xb") as file:
        file.write(save(tensors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    convert(**vars(parser.parse_args()))
