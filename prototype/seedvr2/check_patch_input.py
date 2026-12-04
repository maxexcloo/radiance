"""Run with python -m prototype.seedvr2.check_patch_input SOURCE SHARD LIBREF."""
import argparse
import ctypes as c
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from prototype.imagesr.check_vae import Args, Param, Tensor


def launch(library, name, tensors, parameters):
    operands = (Tensor * len(tensors))(*(Tensor.wrap(t) for t in tensors))
    params = (Param * len(parameters))(*(Param.parse(p) for p in parameters))
    args = Args(operands, len(operands), params, len(params), None, 0, None, 0, 1, -1, 0)
    kernel = getattr(library, f"ref_{name}")
    kernel.argtypes = [c.POINTER(Args), c.c_void_p]
    status = kernel(c.byref(args), None)
    if status:
        raise RuntimeError(f"{name} returned {status}")


def check(source, shard, libref):
    # A still with one empty patch followed by one per upstream [dy, dx, channel] column.
    latent = torch.zeros(14, 38, 33, dtype=torch.bfloat16)
    for column in range(132):
        y, x = divmod(column + 1, 19)
        pixel, channel = divmod(column, 33)
        latent[y * 2 + pixel // 2, x * 2 + pixel % 2, channel] = 1
    rows = 133
    patches = torch.empty(rows, 132, dtype=torch.bfloat16)
    output = torch.empty(rows, 2560, dtype=torch.bfloat16)
    grid = torch.tensor([1, 14, 38], dtype=torch.int32)
    library = c.CDLL(str(libref.resolve()))
    launch(library, "s2d3d", [latent.view(-1, 33), grid, patches],
           ["C=33", "st=1", "sh=2", "sw=2"])
    converted = load_file(shard)
    launch(library, "gemm_nt_bias", [patches, converted["dit.input_projection.weight"],
           converted["dit.input_projection.bias"], None, output], ["K=132", "N=2560"])

    with safe_open(source, framework="pt", device="cpu") as checkpoint:
        bias = checkpoint.get_tensor("vid_in.proj.bias").float()
        weight = checkpoint.get_tensor("vid_in.proj.weight").float()
    expected = torch.cat([bias[None], weight.T + bias]).bfloat16()
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    print(f"{output.numel()} BF16 outputs matched exactly")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "shard", "libref"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    check(args.source, args.shard, args.libref)
