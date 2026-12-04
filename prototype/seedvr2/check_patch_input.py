"""Run with python -m prototype.seedvr2.check_patch_input SOURCE SHARD LIBREF TRACE PLUGIN."""
import argparse
import ctypes as c
import subprocess
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from prototype.imagesr.check_vae import Args, Param, Tensor


def launch(library, name, tensors, parameters):
    operands = (Tensor * len(tensors))(*(Tensor.wrap(t) for t in tensors))
    params = (Param * len(parameters))(*parameters)
    args = Args(operands, len(operands), params, len(params), None, 0, None, 0, 1, -1, 0)
    kernel = getattr(library, f"ref_{name}")
    kernel.argtypes = [c.POINTER(Args), c.c_void_p]
    status = kernel(c.byref(args), None)
    if status:
        raise RuntimeError(f"{name} returned {status}")


def replay(trace, plugin, library, converted, latent):
    rows = latent.shape[0] * latent.shape[1] // 4
    capacity = rows + 1
    lines = subprocess.check_output(
        [trace, plugin, "--denoise", str(capacity), str(rows)], text=True
    ).splitlines()
    maps, ops, names = {}, {}, {}
    tensors = {("n", "0"): None}
    issued = []
    for line in lines:
        kind, *fields = line.split("\t")
        if kind == "map":
            name, source, index, count = fields
            assert (index, count) == ("-1", "0")
            maps[name] = source
        elif kind in ("buffer", "weight"):
            key, name, dtype, *dims = fields
            shape = tuple(map(int, dims))
            dt = {"bf16": torch.bfloat16, "i32": torch.int32}[dtype]
            if kind == "weight":
                tensor = converted[maps[name]]
                assert tensor.shape == shape and tensor.dtype == dt
                tensors["w", key] = tensor
            else:
                tensor = torch.zeros(shape, dtype=dt)
                tensors["b", key] = names[name] = tensor
                if name == "dit.input_latent":
                    tensor[:4 * rows].copy_(latent.view(-1, 33))
                elif name == "dit.latent_grid":
                    tensor.copy_(torch.tensor([1, *latent.shape[:2]]))
        elif kind == "op":
            key, name, *params = fields
            ops[key] = name, params
        elif kind == "issue":
            key, count, *operands = fields
            assert int(count) == rows
            name, params = ops[key]
            args = []
            for operand in operands:
                form, key, offset, length, cols = operand.split(",")
                assert offset == cols == "0"
                tensor = tensors[form, key]
                if int(length):
                    assert 0 < int(length) <= tensor.shape[0]
                    tensor = tensor[:int(length)]
                args.append(tensor)
            resolved = []
            for param in params:
                key, value = param.split("=")
                if key == "M":
                    low, high = map(int, value.split(".."))
                    assert (low, high) == (1, capacity)
                    resolved.append(Param.parse(f"M={count}"))
                elif key == "mode":
                    resolved.append(Param(b"mode", 2, 0, 0, value.encode(), 0))
                else:
                    resolved.append(Param.parse(param))
            launch(library, name, args, resolved)
            issued.append(name)
        else:
            raise ValueError(f"unexpected trace record {kind}")
    assert issued == ["s2d3d", "gemm_nt_bias"]
    assert set(maps.values()) == set(converted)
    assert names["dit.hidden"].shape == (capacity, 2560)
    assert names["dit.hidden"][rows:].count_nonzero() == 0
    return names["dit.hidden"][:rows]


def check(source, shard, libref, trace, plugin):
    # A still with one empty patch followed by one per upstream [dy, dx, channel] column.
    latent = torch.zeros(14, 38, 33, dtype=torch.bfloat16)
    for column in range(132):
        y, x = divmod(column + 1, 19)
        pixel, channel = divmod(column, 33)
        latent[y * 2 + pixel // 2, x * 2 + pixel % 2, channel] = 1
    library = c.CDLL(str(libref.resolve()))
    output = replay(trace, plugin, library, load_file(shard), latent)

    with safe_open(source, framework="pt", device="cpu") as checkpoint:
        bias = checkpoint.get_tensor("vid_in.proj.bias").float()
        weight = checkpoint.get_tensor("vid_in.proj.weight").float()
    expected = torch.cat([bias[None], weight.T + bias]).bfloat16()
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    print(f"{output.numel()} BF16 outputs matched exactly")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "shard", "libref", "trace", "plugin"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    check(args.source, args.shard, args.libref, args.trace, args.plugin)
