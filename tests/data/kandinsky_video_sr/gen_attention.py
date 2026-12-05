"""Regenerate attention.bin offline using head_weights.bin (block 0, head 0, LICENSE.weights).

Pass the Diffusers transformer source identified by gen_golden.py. A missing
head-zero fixture is reconstructed with under 1 MiB of range reads. Pass a cache
directory as a second argument for the 28-head and output-projection replay
(25 MiB of pinned ranges, all weights and generated arrays in that directory).
Append --residual to generate block-zero attention residual inputs in the same cache.
Set RAD_KANDINSKY_FULL_CACHE and RAD_KANDINSKY_RESIDUAL_CACHE to the fixture directory
when running the corresponding cases in kandinsky_nabla_test. Use --block and set
RAD_KANDINSKY_BLOCK=1 alongside the residual cache for the trained feed-forward continuation.
Use --chain and RAD_KANDINSKY_CHAIN_CACHE for the two-block replay.
"""
import ast
import functools
import hashlib
import json
import logging
import math
import struct
import sys
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import BlockMask

repo = "kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers"
rev = "97dec7ebe8b617aecbaac1938d265c7b6cdb35a3"
url = f"https://huggingface.co/{repo}/resolve/{rev}/transformer/diffusion_pytorch_model.safetensors"

def read_range(start, size):
    end = start + size - 1
    req = urllib.request.Request(f"{url}?range={start}-{end}", headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=30) as response:
        assert response.status == 206 and response.headers["Content-Range"] == f"bytes {start}-{end}/3187645192"
        data = response.read(size)
        assert len(data) == size
        return data

torch.set_num_threads(1)
source = Path(sys.argv[1]).read_bytes()
assert hashlib.sha256(source).hexdigest() == "d8fb5449220d2a6a5722aa741290aae6950a6701c6d7db17190aebff934a5143"
module = ast.parse(source)
module.body = [f for f in module.body if getattr(f, "name", "") in {
    "_local_patch", "sliding_tile_mask", "nabla_block_mask", "get_freqs", "apply_rotary", "Kandinsky6SRRoPE3D",
    "Kandinsky6SRAttnProcessor", "_warn_uncompiled_flex_attention"}]
exec(compile(module, sys.argv[1], "exec"))

# The cached head contains Q/K/V rows in that order, then their biases and both RMS gains.
chain = sys.argv[3:] == ["--chain"]
complete = chain or sys.argv[3:] == ["--block"]
residual = complete or sys.argv[3:] == ["--residual"]
full = len(sys.argv) == 3 or residual
directory = Path(sys.argv[2]) if full else Path(__file__).parent
directory.mkdir(exist_ok=True, parents=True)
width = 1792 if full else 64
weights_path = directory / ("full_weights.bin" if full else "head_weights.bin")
if not weights_path.exists():
    header_size, = struct.unpack("<Q", read_range(0, 8))
    assert header_size == 60928
    header = json.loads(read_range(8, header_size))
    def tensor(name, shape, dtype, rows):
        item = header[f"visual_transformer_blocks.0.self_attention.{name}"]
        start, end = item["data_offsets"]
        assert item["shape"] == list(shape) and item["dtype"] == dtype
        return read_range(8 + header_size + start, (end - start) * rows // shape[0])
    layers = ["to_query", "to_key", "to_value"]
    parts = ([tensor(f"{name}.weight", (1792, 1792), "BF16", width) for name in layers]
             + [tensor(f"{name}.bias", (1792,), "BF16", width) for name in layers]
             + [tensor(f"{name}_norm.weight", (64,), "F32", 64) for name in ("query", "key")])
    if full:
        parts += [tensor("out_layer.weight", (1792, 1792), "BF16", width),
                  tensor("out_layer.bias", (1792,), "BF16", width)]
    weights_path.write_bytes(b"".join(parts))
data = bytearray(weights_path.read_bytes())
expected_hash = ("4686f4430dd8959ff23106470fa5d19dec78e07f9da75dfcec361b8781e958fb" if full else
                 "e46084731281ac2c46cafb0b3cdd5cc48eabb10b3e1ed57431ada91444e3091c")
assert hashlib.sha256(data).hexdigest() == expected_hash
wcount = 3 * width * 1792
weights = torch.frombuffer(data, dtype=torch.bfloat16, count=wcount).reshape(3, width, 1792)
biases = torch.frombuffer(data, dtype=torch.bfloat16, count=3 * width, offset=wcount * 2).reshape(3, width)
gain_offset = (wcount + 3 * width) * 2
gains = torch.frombuffer(data, dtype=torch.float32, offset=gain_offset, count=128).reshape(2, 64)
shape = (1, 8, 48) if full else (2, 8, 48)
ids = torch.arange(math.prod(shape)).reshape(shape)
hidden = torch.randn(32, 1792, generator=torch.Generator().manual_seed(31)).bfloat16()
pack = _local_patch(ids, shape, (1, 8, 8)).flatten()
patterns = (pack * 17 + pack // 8 * 13 + pack // 64) % len(hidden)
if full:
    patterns = ((torch.arange(len(pack)) // 64) * 5 + pack % 5) % len(hidden)
rope = Kandinsky6SRRoPE3D((16, 24, 24))(tuple(torch.arange(n) for n in shape), (1, 2, 2))
rope = _local_patch(rope, shape, (1, 8, 8)).reshape(1, -1, 1, 32, 2, 2)
prior = sliding_tile_mask(shape[0], shape[1] // 8, shape[2] // 8, (11, 7, 7), torch.device("cpu"))

attn = SimpleNamespace(num_heads=width // 64, out_layer=nn.Identity())
if full:
    output = torch.frombuffer(data, dtype=torch.bfloat16, offset=gain_offset + 128 * 4)
    attn.out_layer = nn.Linear(width, width, dtype=torch.bfloat16)
    attn.out_layer.load_state_dict({"weight": output[:-width].reshape(width, width), "bias": output[-width:]})
intermediate = {}
for i, role in enumerate(("query", "key", "value")):
    linear = nn.Linear(1792, width, dtype=torch.bfloat16)
    linear.load_state_dict({"weight": weights[i], "bias": biases[i]})
    setattr(attn, "to_" + role, linear)
    linear.register_forward_hook(lambda _, args, x, name=role: intermediate.__setitem__(name, x))
    if i < 2:
        norm = nn.RMSNorm(64, dtype=torch.float32)
        norm.load_state_dict({"weight": gains[i]})
        setattr(attn, role + "_norm", norm)
        norm.register_forward_hook(lambda _, args, x, name=role: intermediate.__setitem__(name + "_norm", x.bfloat16()))

# Use the released processor, replacing only the Flex backend with dense masked math.
logger = logging.getLogger(__name__)
AttentionBackendName = SimpleNamespace(FLEX="flex")
def dispatch_attention_fn(query, key, value, *, attn_mask, **kwargs):
    q, k, v = (x.transpose(1, 2) for x in (query, key, value))
    mask = attn_mask.to_dense().bool()
    visible = mask.repeat_interleave(64, -1).repeat_interleave(64, -2)
    scores = q.float() @ k.float().transpose(-1, -2) / 8
    expected = (scores.masked_fill(~visible, -math.inf).softmax(-1) @ v.float()).bfloat16()
    with sdpa_kernel(SDPBackend.MATH):
        bf16 = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=visible)
    assert (~mask).any() and (mask & ~prior).any()
    intermediate.update(q=q, k=k, mask=mask, sdpa=bf16, joined=expected.transpose(1, 2).reshape(-1, width))
    return expected.transpose(1, 2)

if residual:
    from gen_residual import generate
    generate(directory, read_range, source, attn, Kandinsky6SRAttnProcessor(), shape, rope, prior, intermediate, complete, chain)
    sys.exit(0)

with torch.no_grad():
    expected = Kandinsky6SRAttnProcessor()(attn, hidden[patterns][None], rope,
                                           {"sta_mask": prior, "threshold": 0.8})

if full:
    mask = intermediate["mask"]
    assert mask.view(28, -1).unique(dim=0).size(0) > 1
    with torch.no_grad():
        sdpa_out = attn.out_layer(intermediate["sdpa"].transpose(1, 2).reshape(-1, width))
    with (directory / "full_attention.bin").open("wb") as out:
        out.write(mask.byte().numpy().tobytes())
        for array in (hidden[patterns], intermediate["joined"], expected, sdpa_out):
            out.write(array.contiguous().view(torch.uint16).numpy().astype("<u2").tobytes())
    print(f"{mask.sum().item()}/{mask.numel()} directed block pairs, "
          f"{mask.view(28, -1).unique(dim=0).size(0)} distinct head masks")
    sys.exit(0)

# For this ten-way tie the CPU reference sorts in key order. Longer ties can
# be permuted by Torch's default unstable sort.
ties = torch.zeros(1, 1, 640, 64, dtype=torch.bfloat16)
sta = sliding_tile_mask(1, 1, 10, (11, 7, 7), torch.device("cpu"))
edge = nabla_block_mask(ties, ties, sta, thr=0.8).to_dense()[0, 0, -1]
assert edge.tolist() == [0] + [1] * 9

with Path(__file__).with_name("attention.bin").open("wb") as out:
    out.write(intermediate["mask"].byte().numpy().tobytes())
    first = torch.stack([(patterns == i).nonzero()[0, 0] for i in range(len(hidden))])
    unique = [intermediate[name].reshape(-1, 64)[first] for name in
              ("query", "key", "value", "query_norm", "key_norm")]
    for array in (hidden, *unique, intermediate["q"], intermediate["k"], expected, intermediate["sdpa"]):
        out.write(array.contiguous().view(torch.uint16).numpy().astype("<u2").tobytes())
