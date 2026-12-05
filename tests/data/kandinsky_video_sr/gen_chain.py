"""Stage one visual block from pinned ranges and replay block one on block zero's output."""
import ast

import torch
from diffusers.models.attention import AttentionModuleMixin, FeedForward

from stage_block import load_block, pack, write_bf16


def reference_block(upstream, weights):
    with torch.device("meta"):
        block = upstream["Kandinsky6SRTransformerBlock"](1792, 512, 7168, 64)
    block.load_state_dict({k: v.bfloat16() for k, v in weights.items()}, assign=True)
    return block


def generate(directory, source, upstream, processor, attn, mod, ff, packed, temb, first, rope, prior, trace):
    weights = {}
    for name in ("to_query", "to_key", "to_value", "query_norm", "key_norm", "out_layer"):
        weights.update({f"self_attention.{name}.{k}": v for k, v in getattr(attn, name).state_dict().items()})
    weights.update({"feed_forward." + k: v for k, v in ff.state_dict().items()})
    weights.update({"visual_modulation." + k: v for k, v in mod.state_dict().items()})
    pack(directory, 0, weights)
    weights = load_block(directory, 1)
    pack(directory, 1, weights)

    tree = ast.parse(source)
    tree.body = [n for n in tree.body if getattr(n, "name", "") == "Kandinsky6SRAttention"]
    upstream.update(AttentionModuleMixin=AttentionModuleMixin, FeedForward=FeedForward,
                    Kandinsky6SRAttnProcessor=type(processor))
    exec(compile(tree, "transformer_kandinsky6_sr.py", "exec"), upstream)
    block = reference_block(upstream, weights)
    with (directory / "chain.bin").open("wb") as out:
        write_bf16(out, packed)
        out.write(temb.float().contiguous().numpy().tobytes())
        out.write(trace["mask"].byte().numpy().tobytes())
        write_bf16(out, first)
        second = block(first, temb, rope, {"sta_mask": prior, "threshold": 0.8})
        out.write(trace["mask"].byte().numpy().tobytes())
        write_bf16(out, second)
        print("block one update RMS", (second.float() - first.float()).square().mean().sqrt().item())
