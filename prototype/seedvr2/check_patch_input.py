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
    symbol = "rope_rows" if name == "ds41_rope_rows" else name
    kernel = getattr(library, f"ref_{symbol}")
    kernel.argtypes = [c.POINTER(Args), c.c_void_p]
    status = kernel(c.byref(args), None)
    if status:
        raise RuntimeError(f"{name} returned {status}")


def resolve_params(params, count, capacity):
    resolved = []
    for param in params:
        key, value = param.split("=")
        if key == "M":
            low, high = map(int, value.split(".."))
            assert low == 1 and high == capacity
            resolved.append(Param.parse(f"M={count}"))
        elif key == "value":
            resolved.append(Param(b"value", 4, 0, 0, None, float(value)))
        elif key in ("form", "mode", "tpad"):
            resolved.append(Param(key.encode(), 2, 0, 0, value.encode(), 0))
        else:
            resolved.append(Param.parse(param))
    return resolved


def replay_ops(lines, library, converted, inputs, row_limits, pixels=None):
    maps, ops, names = {}, {}, {}
    tensors = {("n", "0"): None, ("p", "0"): pixels}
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
            dt = {"bf16": torch.bfloat16, "i32": torch.int32, "f32": torch.float32}[dtype]
            if kind == "weight":
                tensor = converted[maps[name]]
                assert tensor.shape == shape and tensor.dtype == dt
                tensors["w", key] = tensor
            else:
                tensor = torch.zeros(shape, dtype=dt)
                tensors["b", key] = names[name] = tensor
                if name in inputs:
                    value = inputs[name]
                    tensor[:value.shape[0]].copy_(value)
        elif kind == "upload":
            key, data = fields
            tensor = tensors["b", key]
            uploaded = torch.frombuffer(bytearray.fromhex(data), dtype=tensor.dtype)
            tensor.view(-1)[:uploaded.numel()].copy_(uploaded)
        elif kind == "op":
            key, name, *params = fields
            ops[key] = name, params
        elif kind == "issue":
            key, count, *operands = fields
            name, params = ops[key]
            active, capacity = row_limits[key] if key in row_limits else row_limits[name]
            assert int(count) == active
            args = []
            for operand in operands:
                form, key, offset, length, cols = operand.split(",")
                offset, cols = int(offset), int(cols)
                if form == "v":
                    assert offset == 0 and int(length) > 0 and cols > 0
                    storage = tensors["b", key].view(-1)
                    args.append(storage[:int(length) * cols].view(int(length), cols))
                    continue
                tensor = tensors[form, key]
                if cols:
                    row, col = divmod(offset, tensor.shape[1])
                    assert 0 <= row < tensor.shape[0] and col + cols <= tensor.shape[1]
                    tensor = tensor[row:, col:col + cols]
                else:
                    assert offset == 0
                if int(length):
                    assert 0 < int(length) <= tensor.shape[0]
                    tensor = tensor[:int(length)]
                args.append(tensor)
            launch(library, name, args, resolve_params(params, count, capacity))
            issued.append(name)
        else:
            raise ValueError(f"unexpected trace record {kind}")
    assert set(maps.values()) == set(converted)
    return names, issued


def replay(trace, plugin, library, converted, noise, encoded):
    _, height, width, _ = noise.shape
    rows = height * width // 4
    capacity = rows + 1

    def command(limit):
        return [trace, plugin, "--denoise", str(limit), str(rows), str(8 * height), str(8 * width)]

    rejected = subprocess.run(command(rows - 1), check=False, capture_output=True, text=True)
    assert rejected.returncode != 0 and "patch capacity" in rejected.stderr
    assert "issue\t" not in rejected.stdout and "upload\t" not in rejected.stdout
    lines = subprocess.check_output(command(capacity), text=True).splitlines()
    inputs = {"dit.x_t": noise.reshape(-1, 16), "dit.encoded_lq": encoded.reshape(-1, 16)}
    limits = dict.fromkeys(("cast", "fill"), (4 * rows, 4 * capacity))
    limits.update(dict.fromkeys(("s2d3d", "gemm_nt_bias"), (rows, capacity)))
    names, issued = replay_ops(lines, library, converted, inputs, limits)
    assert issued == ["cast", "cast", "fill", "s2d3d", "gemm_nt_bias"]
    assert names["dit.latent_grid"].tolist() == [1, height, width]
    assert names["dit.hidden"].shape == (capacity, 2560)
    assert names["dit.hidden"][rows:].count_nonzero() == 0
    return names["dit.input_latent"][:4 * rows], names["dit.hidden"][:rows]


def check(source, shard, libref, trace, plugin):
    # Independent, signed BF16 inputs at the sampler and scaled VAE boundaries.
    height, width = 14, 38
    rng = torch.Generator().manual_seed(2026)
    shape = (1, height, width, 16)
    noise = torch.randn(shape, generator=rng, dtype=torch.bfloat16)
    encoded = (torch.randn(shape, generator=rng, dtype=torch.float16) * 0.9152).bfloat16()
    library = c.CDLL(str(libref.resolve()))
    conditioned, output = replay(trace, plugin, library, load_file(shard), noise, encoded)

    # Pinned get_condition("sr") and NaPatchIn: THWC, then [dy, dx, channel].
    reference = torch.cat([noise, encoded, torch.ones_like(encoded[..., :1])], dim=-1)
    torch.testing.assert_close(conditioned, reference.reshape(-1, 33), atol=0, rtol=0)
    patches = reference.reshape(height // 2, 2, width // 2, 2, 33)
    patches = patches.permute(0, 2, 1, 3, 4).reshape(-1, 132)
    with safe_open(source, framework="pt", device="cpu") as checkpoint:
        bias = checkpoint.get_tensor("vid_in.proj.bias").float()
        weight = checkpoint.get_tensor("vid_in.proj.weight").float()
    expected = torch.nn.functional.linear(patches.float(), weight, bias).bfloat16()
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    bf16 = torch.nn.functional.linear(patches, weight.bfloat16(), bias.bfloat16())
    assert torch.all((bf16 == output) | (torch.nextafter(bf16, output) == output))
    print(f"{conditioned.numel()} conditioning and {output.numel()} projected values match the "
          f"FP32 reference rounded to BF16. PyTorch BF16 linear differences of one BF16 step: "
          f"{(bf16 != output).sum().item()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "shard", "libref", "trace", "plugin"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    check(args.source, args.shard, args.libref, args.trace, args.plugin)
