"""Stage one visual block from pinned ranges and replay block one on block zero's output."""
import ast
import hashlib
import json
from typing import Any

import torch
from torch import Tensor, nn
from diffusers.models.attention import AttentionModuleMixin, FeedForward
from safetensors.torch import load_file


def load_next(directory, read_range):
    path = directory / "block-1.safetensors"
    if not path.exists():
        header = json.loads(read_range(8, 60928))
        items = {k: v for k, v in header.items() if k.startswith("visual_transformer_blocks.1.")}
        payload = bytearray()
        for dtype in ("F32", "BF16"):
            entries = sorted((v["data_offsets"], v) for v in items.values() if v["dtype"] == dtype)
            start, end = entries[0][0][0], entries[-1][0][1]
            assert sum(b - a for (a, b), _ in entries) == end - start
            offset = len(payload)
            payload.extend(read_range(60936 + start, end - start))
            for (a, b), item in entries:
                item["data_offsets"] = [offset + a - start, offset + b - start]
        header = json.dumps(items, sort_keys=True, separators=(",", ":")).encode()
        header += b" " * (-len(header) % 8)
        with path.open("wb") as out:
            out.write(len(header).to_bytes(8, "little"))
            out.write(header)
            out.write(payload)
    with path.open("rb") as src:
        assert hashlib.file_digest(src, "sha256").hexdigest() == "ab31752e23b1bf5ae761d9a0adfad4d941bda79425d0b7fdc147e4030fc0be7d"
    return {k.removeprefix("visual_transformer_blocks.1."): v for k, v in load_file(path).items()}


def write_bf16(file, value):
    file.write(value.contiguous().bfloat16().view(torch.uint16).numpy().tobytes())


def pack(directory, index, weights):
    names = [f"self_attention.to_{role}.{attr}" for attr in ("weight", "bias") for role in ("query", "key", "value")]
    names += [f"self_attention.{role}_norm.weight" for role in ("query", "key")]
    names += [f"{module}.out_layer.{attr}" for module in ("self_attention", "visual_modulation")
              for attr in ("weight", "bias")]
    names += ["feed_forward.net.0.proj.weight", "feed_forward.net.2.weight"]
    with (directory / f"visual_block_{index}.bf16").open("wb") as out:
        for name in names:
            write_bf16(out, weights[name])


def generate(directory, read_range, source, upstream, processor, attn, mod, ff, packed, temb, first, rope, prior, trace):
    weights = {}
    for name in ("to_query", "to_key", "to_value", "query_norm", "key_norm", "out_layer"):
        weights.update({f"self_attention.{name}.{k}": v for k, v in getattr(attn, name).state_dict().items()})
    weights.update({"feed_forward." + k: v for k, v in ff.state_dict().items()})
    weights.update({"visual_modulation." + k: v for k, v in mod.state_dict().items()})
    pack(directory, 0, weights)
    weights = load_next(directory, read_range)
    pack(directory, 1, weights)

    tree = ast.parse(source)
    tree.body = [n for n in tree.body if getattr(n, "name", "") == "Kandinsky6SRAttention"]
    upstream.update(AttentionModuleMixin=AttentionModuleMixin, FeedForward=FeedForward,
                    Kandinsky6SRAttnProcessor=type(processor))
    exec(compile(tree, "transformer_kandinsky6_sr.py", "exec"), upstream)
    with torch.device("meta"):
        block = upstream["Kandinsky6SRTransformerBlock"](1792, 512, 7168, 64)
    block.load_state_dict({k: v.bfloat16() for k, v in weights.items()}, assign=True)
    with (directory / "chain.bin").open("wb") as out:
        write_bf16(out, packed)
        out.write(temb.float().contiguous().numpy().tobytes())
        out.write(trace["mask"].byte().numpy().tobytes())
        write_bf16(out, first)
        second = block(first, temb, rope, {"sta_mask": prior, "threshold": 0.8})
        out.write(trace["mask"].byte().numpy().tobytes())
        write_bf16(out, second)
        print("block one update RMS", (second.float() - first.float()).square().mean().sqrt().item())
