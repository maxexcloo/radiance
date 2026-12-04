"""Prepare block-zero SwiGLU projections, modulation and residual gates."""
import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save

from prototype.seedvr2.block_schema import parameter_streams
from prototype.seedvr2.prepare_block0_input import timestep, weight


def mlp_weights(checkpoint, time, index):
    time = time[:, 1]
    tensors = {}
    for branch in parameter_streams(index):
        prefix = f"dit.block{index}.{branch}.mlp"
        for coord, mode in enumerate(("shift", "scale", "gate")):
            learned = weight(checkpoint, f"blocks.{index}.ada.{branch}.mlp_{mode}", (2560,))
            effective = time[:, coord] + learned
            tensors[f"{prefix}.{mode}"] = effective[None] if mode == "shift" else effective
        matrices = [weight(checkpoint, f"blocks.{index}.mlp.{branch}.{proj}.weight", (6912, 2560))
                    for proj in ("proj_in_gate", "proj_in")]
        tensors[prefix + ".gate_up.weight"] = torch.cat(matrices)
        tensors[prefix + ".out.weight"] = weight(checkpoint, f"blocks.{index}.mlp.{branch}.proj_out.weight", (2560, 6912))
    return tensors


def convert(source, time_source, output):
    with safe_open(time_source, framework="pt", device="cpu") as checkpoint:
        time = timestep(checkpoint)
    with safe_open(source, framework="pt", device="cpu") as checkpoint:
        tensors = mlp_weights(checkpoint, time, 0)
    with output.open("xb") as file:
        file.write(save(tensors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "time_source", "output"):
        parser.add_argument(name, type=Path)
    convert(**vars(parser.parse_args()))
