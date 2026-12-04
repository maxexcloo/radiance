"""Replay the native architecture's small VAE graph against upstream libref."""
import argparse
from collections import Counter
import ctypes as c
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from contextlib import ExitStack
from safetensors.torch import load_file

DTYPES = {"f32": (1, torch.float32), "bf16": (3, torch.bfloat16),
          "u8": (9, torch.uint8), "i32": (11, torch.int32)}
KEYS = {"eps", "scale", "t"}
TEXT = {"pad", "dtype", "act", "from", "to"}


class Tensor(c.Structure):
    _fields_ = [
        ("data", c.c_void_p), ("dtype", c.c_uint32), ("rank", c.c_uint32),
        ("shape", c.c_int64 * 6), ("stride", c.c_int64 * 6),
    ]

    @classmethod
    def wrap(cls, tensor):
        if tensor is None:
            return cls()
        dtype = next(code for code, kind in DTYPES.values() if tensor.dtype == kind)
        return cls(tensor.data_ptr(), dtype, tensor.dim(),
                   (c.c_int64 * 6)(*tensor.shape), (c.c_int64 * 6)(*tensor.stride()))


class Param(c.Structure):
    _fields_ = [("key", c.c_char_p), ("kind", c.c_int), ("integer", c.c_longlong),
                ("high", c.c_longlong), ("string", c.c_char_p), ("floating", c.c_double)]

    @classmethod
    def parse(cls, text):
        key, value = text.split("=", 1)
        if key in KEYS:
            return cls(key.encode(), 4, 0, 0, None, float(value))
        if key in TEXT:
            return cls(key.encode(), 2, 0, 0, value.encode(), 0)
        return cls(key.encode(), 1, int(value), 0, None, 0)


class Args(c.Structure):
    _fields_ = [
        ("tensors", c.POINTER(Tensor)), ("count", c.c_int),
        ("params", c.POINTER(Param)), ("nparams", c.c_int),
        ("scratch", c.c_void_p), ("scratch_bytes", c.c_int64), ("instance", c.c_void_p),
        ("rank", c.c_int), ("world_size", c.c_int), ("kv_used_max", c.c_int32),
        ("wgp_count", c.c_int32),
    ]


def fast_dit(name, tensors):
    if name == "gemm_nt":
        x, weight, output = tensors
        output.copy_(F.linear(x, weight))
    elif name == "gemm_nt_bias":
        x, weight, bias, _, output = tensors
        output.copy_(F.linear(x, weight, bias))
    elif name == "attn_dense":
        q, k, v, _, output = tensors
        q, k, v = (x.view(-1, 20, 128).transpose(0, 1)[None] for x in (q, k, v))
        output.copy_(F.scaled_dot_product_attention(q, k, v)[0].transpose(0, 1).reshape_as(output))
    elif name == "gelu":
        x, output = tensors
        output.copy_(F.gelu(x))
    else:
        return False
    return True


def run(plugin, trace_tool, kernel_library, weights, fixture, transformer=None, custom=None,
        layers=1, output_mod=None):
    reference = c.CDLL(str(kernel_library))
    dit = transformer is not None
    if dit:
        custom_op = c.CDLL(str(custom)).imagesr_ref_custom_op
        custom_op.argtypes = [c.c_char_p, c.POINTER(Args)]
        custom_op.restype = c.c_int
    expected = load_file(fixture)
    factor = 1
    if dit and layers == 50:
        with safe_open(fixture, framework="pt") as recording:
            factor = int(recording.metadata()["factor"])
        tile = "tile.0."
        expected = {
            "input": (2 * expected[tile + "pixels"] - 1).bfloat16(),
            "mode": (expected[tile + "encoded"] / 0.3611).bfloat16(),
            "prediction": expected[tile + "prediction"],
            "decoder_input": (expected[tile + "corrected"] / 0.3611).bfloat16(),
            "output_mod": load_file(output_mod)[f"imagesr_output_mod_x{factor}"],
        }
    pixels = expected["input"][0].permute(1, 2, 0).contiguous()
    height, width, _ = pixels.shape
    bounds = torch.tensor([[0, height * width // 256]], dtype=torch.int32)
    trace = subprocess.check_output(
        [trace_tool, plugin, str(layers if dit else 0), str(height), str(width), str(factor)], text=True
    )
    operations, mapping, weight_tensors, names = {}, {}, {}, {}
    buffers, descriptors = {}, {}
    section = None
    remaining_uses = Counter()
    tracing_dit = False
    for line in trace.splitlines():
        if line.startswith("pass\t"):
            tracing_dit = line == "pass\tdenoise"
        if tracing_dit and line.startswith("issue\t"):
            remaining_uses.update(int(o.split(",")[1]) for o in line.split("\t")[3:] if o.startswith("b,"))
    with ExitStack() as stack:
        vae = stack.enter_context(safe_open(weights, framework="pt"))
        if dit:
            dit_file = stack.enter_context(safe_open(transformer, framework="pt"))
        else:
            dit_file = None
        for line in trace.splitlines():
            kind, *fields = line.split("\t")
            if kind == "map":
                name, source, start, count = fields
                mapping[name] = source, int(start), int(count)
            elif kind in {"buffer", "weight"}:
                key, name, dtype, *shape = fields
                shape = tuple(map(int, shape))
                key = int(key)
                if kind == "weight":
                    source, start, count = mapping[name]
                    if name.startswith("transformer.imagesr_output_mod_x"):
                        if name != f"transformer.imagesr_output_mod_x{factor}":
                            continue
                        tensor = expected["output_mod"]
                    elif source.startswith("transformer."):
                        tensor = dit_file.get_tensor(source.removeprefix("transformer."))
                    else:
                        tensor = vae.get_tensor(source.removeprefix("vae."))
                    if start >= 0:
                        tensor = tensor[start:start + count]
                    assert tensor.shape == shape, name
                    weight_tensors[key] = tensor.to(DTYPES[dtype][1])
                else:
                    descriptors[key] = DTYPES[dtype][1], shape
                    names[name] = key
                    if dit and name == "imagesr.mode":
                        buffers[key] = expected["mode"][0].permute(1, 2, 0).reshape(-1, 16).contiguous()
            elif kind == "pass":
                section = fields[0]
            elif kind == "op":
                key, name, *params = fields
                operations[int(key)] = name, (Param * len(params))(*(Param.parse(p) for p in params))
            elif kind == "issue" and (not dit or section == "denoise"):
                key, rows, *operands = fields
                name, params = operations[int(key)]
                tensors = []
                for operand in operands:
                    form, idx, offset, operand_rows, cols = operand.split(",")
                    idx, offset, operand_rows, cols = map(int, (idx, offset, operand_rows, cols))
                    if form == "n":
                        tensor = None
                    elif form == "p":
                        tensor = pixels.reshape(operand_rows, cols)
                    elif form == "c":
                        tensor = bounds[:, idx:]
                    elif form == "w":
                        tensor = weight_tensors[idx]
                    else:
                        dtype, shape = descriptors[idx]
                        pitch = shape[-1]
                        if idx not in buffers:
                            if cols:
                                extent = operand_rows, cols
                            elif dit or len(shape) == 1:
                                extent = shape
                            else:
                                extent = int(rows), pitch
                            buffers[idx] = torch.empty(extent, dtype=dtype)
                        tensor = buffers[idx]
                        if operand_rows or cols:
                            if operand_rows:
                                pitch = tensor.numel() // operand_rows
                                tensor = tensor.reshape(operand_rows, pitch)
                            tensor = tensor[:, offset:offset + (cols or tensor.shape[-1])]
                    tensors.append(tensor)
                if dit:
                    for operand in operands:
                        form, idx, *_ = operand.split(",")
                        if form == "b":
                            idx = int(idx)
                            remaining_uses[idx] -= 1
                            if not remaining_uses[idx] and idx not in {
                                names.get("transformer.out_layer.out_layer.result"), names.get("imagesr.corrected")
                            }:
                                del buffers[idx]
                if dit and layers == 50 and fast_dit(name, tensors):
                    continue
                operands = (Tensor * len(tensors))(*(Tensor.wrap(t) for t in tensors))
                args = Args(operands, len(tensors), params, len(params), None, 0, None, 0, 1, -1, 0)
                if name.startswith("imagesr_"):
                    status = custom_op(name.encode(), c.byref(args))
                else:
                    launch = getattr(reference, f"ref_{name}")
                    launch.argtypes = [c.POINTER(Args), c.c_void_p]
                    launch.restype = c.c_int
                    status = launch(c.byref(args), None)
                if status:
                    raise RuntimeError(f"{name} ({key}) returned {status}")

    if dit:
        prediction = buffers[names["transformer.out_layer.out_layer.result"]]
        prediction = prediction.reshape(1, height // 16, width // 16, 16, 2, 2)
        prediction = prediction.permute(0, 1, 4, 2, 5, 3).reshape(expected["prediction"].shape)
        corrected = buffers[names["imagesr.corrected"]].view(height // 8, width // 8, 16)
        comparisons = (
            ("prediction", prediction, expected["prediction"]),
            ("corrected", corrected, expected["decoder_input"][0].permute(1, 2, 0)),
        )
    else:
        encoder = buffers[names["imagesr.mode"]].view(height // 8, width // 8, 16)
        comparisons = (
            ("mode", encoder, expected["mode"][0].permute(1, 2, 0)),
            ("decoded", tensors[0].view(height, width, 3), expected["decoded"][0].permute(1, 2, 0)),
        )
    metrics = {}
    for label, actual, target in comparisons:
        delta = actual.float() - target.float()
        metrics[label] = dict(mae=delta.abs().mean().item(), max=delta.abs().max().item(),
                              rmse=delta.square().mean().sqrt().item())
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plugin", "trace", "reference_library", "weights", "fixture"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--transformer", type=Path)
    parser.add_argument("--custom-kernels", type=Path)
    parser.add_argument("--layers", type=int, choices=[1, 50], default=1)
    parser.add_argument("--output-mod", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    arguments = parser.parse_args()
    torch.set_num_threads(arguments.threads)
    run(arguments.plugin, arguments.trace, arguments.reference_library, arguments.weights, arguments.fixture,
        arguments.transformer, arguments.custom_kernels, arguments.layers, arguments.output_mod)
