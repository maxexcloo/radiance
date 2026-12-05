"""Generate the pinned DX head oracle or an offline streamed prefix ending at that head."""
import ast
import struct

import torch
from diffusers.models.attention import AttentionModuleMixin, FeedForward

from gen_chain import reference_block
from stage_block import load_block, load_slice, write_bf16


@torch.no_grad()
def generate(directory, source, upstream, depth):
    if depth and not 2 <= depth <= 32:
        raise ValueError("stack depth must be 2 through 32")
    names = {"_local_merge", "Kandinsky6SROutLayer", "Kandinsky6SRModulation", "apply_scale_shift",
             "Kandinsky6SRAttention", "Kandinsky6SRTransformerBlock", "apply_gate_sum"}
    tree = ast.parse(source)
    tree.body = [n for n in tree.body if getattr(n, "name", "") in names]
    upstream.update(AttentionModuleMixin=AttentionModuleMixin, FeedForward=FeedForward,
                    get_parameter_dtype=lambda m: next(m.parameters()).dtype)
    exec(compile(tree, "transformer_kandinsky6_sr.py", "exec"), upstream)
    shape = (1, 8, 48) if depth else (2, 16, 24)
    rows = shape[0] * shape[1] * shape[2]
    if depth:
        # Continue upstream at the already qualified first block. Native starts at the patch embedding.
        with (directory / "chain.bin").open("rb") as f:
            def read(dtype, count):
                return torch.frombuffer(bytearray(f.read(count * dtype.itemsize)), dtype=dtype).reshape(1, -1)
            packed = read(torch.bfloat16, rows * 1792).reshape(1, rows, 1792)
            temb = read(torch.float32, 512)
            f.seek(28 * 6 * 6, 1)
            state = read(torch.bfloat16, rows * 1792).reshape_as(packed)
        rope = upstream["Kandinsky6SRRoPE3D"]((16, 24, 24))(tuple(torch.arange(n) for n in shape), (1, 2, 2))
        rope = upstream["_local_patch"](rope, shape, (1, 8, 8)).reshape(1, rows, 1, 32, 2, 2)
        prior = upstream["sliding_tile_mask"](1, 1, 6, (11, 7, 7), torch.device("cpu"))
        for index in range(1, depth):
            block = reference_block(upstream, load_block(directory, index, fetch=False))
            state = block(state, temb, rope, {"sta_mask": prior, "threshold": 0.8})
            del block
    else:
        gen = torch.Generator().manual_seed(1483)
        packed = torch.randn(1, rows, 1792, generator=gen).bfloat16()
        state = packed
        temb = torch.randn(1, 512, generator=gen)

    weights = load_slice(directory, "out_layer.", "dx.safetensors")
    with torch.device("meta"):
        head = upstream["Kandinsky6SROutLayer"](1792, 512, 640, (1, 1, 1))
    head.load_state_dict(weights, assign=True)
    with (directory / "dx_weights.bin").open("wb") as out:
        for key in ("modulation.out_layer.weight", "modulation.out_layer.bias", "out_layer.weight", "out_layer.bias"):
            value = weights[key]
            if key.startswith("modulation."):
                assert value.dtype == torch.float32
                out.write(value.numpy().tobytes())
            else:
                assert value.dtype == torch.bfloat16
                write_bf16(out, value)
    raster = upstream["_local_merge"](state.reshape(1, -1, 64, 1792), shape, (1, 8, 8), dim=1)
    expected = head(raster, temb)
    assert expected.shape == (1, *shape, 640)
    if not depth:
        for control in (head(state.reshape_as(raster), temb), head(raster, -temb), expected.flip(1)):
            change = (control.float() - expected.float()).square().mean().sqrt().item()
            print("DX control RMS", change)
            assert change > 0.1
    with (directory / f"dx_{depth}.bin").open("wb") as out:
        out.write(struct.pack("<3i", *shape))
        write_bf16(out, packed)
        out.write(temb.numpy().tobytes())
        write_bf16(out, expected)
