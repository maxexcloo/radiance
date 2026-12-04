"""Convert one separate-modality SeedVR2 block's 29 E4M3FN tensors for the fixed one-step still graph."""
import argparse
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save

from prototype.seedvr2.prepare_block0_feedforward import mlp_weights
from prototype.seedvr2.prepare_block0_input import qkv_weights, timestep
from prototype.seedvr2.prepare_block0_residual import residual_weights
from prototype.seedvr2.prepare_mmrope import rotary_weights


def block_weights(index, time, qkv_source, residual_source, mlp_source):
    return (qkv_weights(qkv_source, time, index) | rotary_weights(qkv_source, index)
            | residual_weights(residual_source, time, index) | mlp_weights(mlp_source, time, index))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "time_source", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--block", type=int, required=True, choices=range(10))
    args = parser.parse_args()
    with safe_open(args.time_source, framework="pt", device="cpu") as src:
        time = timestep(src)
    with safe_open(args.source, framework="pt", device="cpu") as src:
        tensors = block_weights(args.block, time, src, src, src)
    with args.output.open("xb") as f:
        f.write(save(tensors))
