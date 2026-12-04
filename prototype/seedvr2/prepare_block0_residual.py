"""Prepare BF16 output projections and the fixed timestep's two AdaSingle attention gates."""
import argparse
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save

from prototype.seedvr2.prepare_block0_input import timestep, weight


def convert(source, time_source, output):
    with safe_open(time_source, framework="pt", device="cpu") as checkpoint:
        time_gate = timestep(checkpoint)[:, 0, 2]
    tensors = {}
    with safe_open(source, framework="pt", device="cpu") as checkpoint:
        for branch in ("vid", "txt"):
            prefix = f"dit.block0.{branch}"
            for suffix, shape in (("weight", (2560, 2560)), ("bias", (2560,))):
                tensors[f"{prefix}.out.{suffix}"] = weight(checkpoint, f"blocks.0.attn.proj_out.{branch}.{suffix}", shape)
            gate = weight(checkpoint, f"blocks.0.ada.{branch}.attn_gate", (2560,))
            tensors[f"{prefix}.attn_gate"] = time_gate + gate
    with output.open("xb") as file:
        file.write(save(tensors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "time_source", "output"):
        parser.add_argument(name, type=Path)
    convert(**vars(parser.parse_args()))
