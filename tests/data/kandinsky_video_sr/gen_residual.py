"""Block-zero attention residual oracle for gen_attention.py --residual."""
import ast
import hashlib
import json
import math
from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor, nn
from diffusers.models.embeddings import Timesteps, TimestepEmbedding


@torch.no_grad()
def generate(directory, read_range, source, attn, processor, shape, rope, prior, intermediate):
    # Diffusers v0.42.0 model_loading_utils matches whole path components for
    # retained FP32 modules: time_embeddings and pooled_bias match, visual_modulation does not.
    specs = [
        ("time_embeddings.timestep_embedder.linear_1.weight", (512, 1792), "F32"),
        ("time_embeddings.timestep_embedder.linear_1.bias", (512,), "F32"),
        ("time_embeddings.timestep_embedder.linear_2.weight", (512, 512), "F32"),
        ("time_embeddings.timestep_embedder.linear_2.bias", (512,), "F32"),
        ("pooled_bias", (512,), "BF16"),
        ("visual_transformer_blocks.0.visual_modulation.out_layer.weight", (10752, 512), "F32"),
        ("visual_transformer_blocks.0.visual_modulation.out_layer.bias", (10752,), "F32"),
        ("visual_embeddings.in_layer.weight", (1792, 129), "BF16"),
        ("visual_embeddings.in_layer.bias", (1792,), "BF16"),
    ]
    path = directory / "residual_weights.bin"
    if not path.exists():
        header = json.loads(read_range(8, 60928))
        parts = []
        for name, dims, dtype in specs:
            item = header[name]
            assert item["shape"] == list(dims) and item["dtype"] == dtype
            start, end = item["data_offsets"]
            count = (end - start) // (2 if dims[0] == 10752 else 1)
            parts.append(read_range(60936 + start, count))
        path.write_bytes(b"".join(parts))
    raw = bytearray(path.read_bytes())
    assert hashlib.sha256(raw).hexdigest() == "e2c74430882623385931d06f9f51f98416dc36d1f44027d5a73a462a954d16d4"
    weights = {}
    offset = 0
    for name, dims, dtype in specs:
        dims = (5376, *dims[1:]) if dims[0] == 10752 else dims
        dtype = torch.float32 if dtype == "F32" else torch.bfloat16
        t = torch.frombuffer(raw, dtype=dtype, count=torch.Size(dims).numel(), offset=offset).reshape(dims)
        weights[name] = t
        offset += t.nbytes
    assert offset == len(raw)

    tree = ast.parse(source)
    tree.body = [n for n in tree.body if getattr(n, "name", "") in {
        "Kandinsky6SRTimeEmbeddings", "Kandinsky6SRModulation", "Kandinsky6SRVisualEmbeddings",
        "Kandinsky6SRTransformerBlock", "apply_gate_sum", "apply_scale_shift", "_local_patch"}]
    upstream = dict(globals(), get_parameter_dtype=lambda m: next(m.parameters()).dtype)
    exec(compile(tree, "transformer_kandinsky6_sr.py", "exec"), upstream)
    time = upstream["Kandinsky6SRTimeEmbeddings"](1792, 512)
    visual = upstream["Kandinsky6SRVisualEmbeddings"](129, 1792, (1, 1, 1)).bfloat16()
    mod = upstream["Kandinsky6SRModulation"](512, 1792, 3).bfloat16()
    for prefix, module in [("time_embeddings.", time), ("visual_embeddings.", visual),
                           ("visual_transformer_blocks.0.visual_modulation.", mod)]:
        module.load_state_dict({k[len(prefix):]: value for k, value in weights.items() if k.startswith(prefix)})
    for norm in (attn.query_norm, attn.key_norm):
        norm.bfloat16()  # BF16-loaded gains; the processor widens Q/K for the normalisation.
    gen = torch.Generator().manual_seed(417)
    noise = torch.randn(1, *shape, 64, generator=gen)
    low = torch.randn(1, shape[0], 1, shape[2] // 8, 64, generator=gen).repeat_interleave(8, 3)
    latent = torch.zeros(1, *shape, 129, dtype=torch.bfloat16)
    latent[..., :64] = 0.7 * noise + (1 - 0.7**2)**0.5 * low
    packed = upstream["_local_patch"](visual(latent), shape, (1, 8, 8), dim=1).flatten(1, 2)
    # Run the pinned block forward up to its FF input. Only the first three
    # modulation chunks are read on the attention branch.
    captured = {}
    class BoundaryReached(Exception):
        pass

    def modulation(embedding):
        params = mod(embedding)
        captured["params"] = params
        return nn.functional.pad(params, (0, params.shape[-1]))

    def attention(x, rotary, sparse):
        captured["conditioned"] = x
        if step == 500:
            raise BoundaryReached
        captured["update"] = processor(attn, x, rotary, sparse)
        return captured["update"]

    def before_feed_forward(widened_residual):
        captured["residual"] = widened_residual.bfloat16()
        raise BoundaryReached

    block = SimpleNamespace(visual_modulation=modulation, self_attention_norm=nn.LayerNorm(
        1792, elementwise_affine=False), self_attention=attention, feed_forward_norm=before_feed_forward,
        feed_forward=nn.Identity())
    result = [packed]
    for step in (1000.0, 500.0):
        temb = time(torch.tensor([step])) + weights["pooled_bias"].float()
        captured.clear()
        try:
            upstream["Kandinsky6SRTransformerBlock"].forward(block, packed, temb, rope,
                                                              {"sta_mask": prior, "threshold": 0.8})
        except BoundaryReached:
            pass
        result.extend([temb, captured["params"], captured["conditioned"]])
        if step == 1000:
            result.extend([captured["update"], captured["residual"]])
            control = captured["conditioned"]
        else:
            change = (control.float() - captured["conditioned"].float()).square().mean().sqrt().item()
            print(f"timestep control: conditioned input RMS change {change:.6g}")
            assert change > 0.05
    with (directory / "residual.bin").open("wb") as out:
        out.write(intermediate["mask"].byte().numpy().tobytes())
        for x in result:
            dtype = "<f4" if x.dtype == torch.float32 else "<u2"
            data = x if x.dtype == torch.float32 else x.view(torch.uint16)
            out.write(data.contiguous().numpy().astype(dtype).tobytes())
