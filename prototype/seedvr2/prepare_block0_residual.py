"""Prepare BF16 output projections and the fixed timestep's two AdaSingle attention gates."""
import argparse
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save

from prototype.seedvr2.block_schema import parameter_streams
from prototype.seedvr2.prepare_block0_input import timestep, weight


def residual_weights(checkpoint, time, index):
    time_gate = time[:, 0, 2]
    tensors = {}
    for branch in parameter_streams(index):
        prefix = f"dit.block{index}.{branch}"
        for suffix, shape in (("weight", (2560, 2560)), ("bias", (2560,))):
            tensors[f"{prefix}.out.{suffix}"] = weight(checkpoint, f"blocks.{index}.attn.proj_out.{branch}.{suffix}", shape)
        gate = weight(checkpoint, f"blocks.{index}.ada.{branch}.attn_gate", (2560,))
        tensors[f"{prefix}.attn_gate"] = time_gate + gate
    return tensors


def convert(source, time_source, output):
    with safe_open(time_source, framework="pt", device="cpu") as checkpoint:
        time = timestep(checkpoint)
    with safe_open(source, framework="pt", device="cpu") as checkpoint:
        tensors = residual_weights(checkpoint, time, 0)
    with output.open("xb") as file:
        file.write(save(tensors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "time_source", "output"):
        parser.add_argument(name, type=Path)
    convert(**vars(parser.parse_args()))
