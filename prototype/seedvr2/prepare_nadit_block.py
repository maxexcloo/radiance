"""Convert one SeedVR2 block's separate or shared E4M3FN tensors for the fixed one-step still graph."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors import safe_open
from safetensors.torch import save_file

from prototype.seedvr2.block_schema import BLOCKS
from prototype.seedvr2.prepare_block0_feedforward import mlp_weights
from prototype.seedvr2.prepare_block0_input import qkv_weights, timestep
from prototype.seedvr2.prepare_block0_residual import residual_weights
from prototype.seedvr2.prepare_mmrope import rotary_weights


def block_weights(index, time, qkv_source, residual_source, mlp_source):
    return (qkv_weights(qkv_source, time, index) | rotary_weights(qkv_source, index)
            | residual_weights(residual_source, time, index) | mlp_weights(mlp_source, time, index))


def write_block(source, index, time, output):
    with safe_open(source, framework="pt", device="cpu") as src:
        tensors = block_weights(index, time, src, src, src)
    # Stream one shard to disk, then install the complete file without overwriting a prior result.
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "shard.safetensors"
        save_file(tensors, staged)
        output.hardlink_to(staged)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "time_source", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--block", type=int, required=True, choices=BLOCKS)
    args = parser.parse_args()
    with safe_open(args.time_source, framework="pt", device="cpu") as src:
        time = timestep(src)
    write_block(args.source, args.block, time, args.output)
