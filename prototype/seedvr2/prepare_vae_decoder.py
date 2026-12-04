"""Extract the decoder input weights from ema_vae_fp16.safetensors."""
import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save

from prototype.seedvr2.prepare_vae_stem import SCALING_FACTOR, copy_pair


def convert(source, output):
    tensors = {"vae.inverse_scaling_factor": torch.tensor([1.0 / SCALING_FACTOR], dtype=torch.float32)}
    with safe_open(source, framework="pt", device="cpu") as file:
        copy_pair(file, tensors, "decoder.conv_in", (512, 16, 3, 3, 3))
        for layer in (1, 2):
            copy_pair(file, tensors, f"decoder.mid_block.resnets.0.norm{layer}", (512,))
            copy_pair(file, tensors, f"decoder.mid_block.resnets.0.conv{layer}", (512, 512, 3, 3, 3))
    with output.open("xb") as file:
        file.write(save(tensors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.source, args.output)
