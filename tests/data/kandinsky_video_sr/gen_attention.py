"""Regenerate attention.bin offline using head_weights.bin (block 0, head 0, LICENSE.weights).

Pass the Diffusers transformer source identified by gen_golden.py. A missing
weight fixture is reconstructed from the pinned model with under 1 MiB of range reads.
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
weights_path = Path(__file__).with_name("head_weights.bin")
if not weights_path.exists():
    header_size, = struct.unpack("<Q", read_range(0, 8))
    assert header_size == 60928
    header = json.loads(read_range(8, header_size))
    def tensor(name, shape, dtype):
        item = header[f"visual_transformer_blocks.0.self_attention.{name}"]
        start, end = item["data_offsets"]
        assert item["shape"] == list(shape) and item["dtype"] == dtype
        return read_range(8 + header_size + start, (end - start) * 64 // shape[0])
    layers = ["to_query", "to_key", "to_value"]
    weights_path.write_bytes(b"".join(
        [tensor(f"{name}.weight", (1792, 1792), "BF16") for name in layers]
        + [tensor(f"{name}.bias", (1792,), "BF16") for name in layers]
        + [tensor(f"{name}_norm.weight", (64,), "F32") for name in ("query", "key")]))
data = bytearray(weights_path.read_bytes())
assert hashlib.sha256(data).hexdigest() == "e46084731281ac2c46cafb0b3cdd5cc48eabb10b3e1ed57431ada91444e3091c"
weights = torch.frombuffer(data, dtype=torch.bfloat16, count=192 * 1792).reshape(3, 64, 1792)
biases = torch.frombuffer(data, dtype=torch.bfloat16, count=192, offset=192 * 1792 * 2).reshape(3, 64)
gains = torch.frombuffer(data, dtype=torch.float32, offset=(192 * 1792 + 192) * 2).reshape(2, 64)
shape = (2, 8, 48)
ids = torch.arange(math.prod(shape)).reshape(shape)
hidden = torch.randn(32, 1792, generator=torch.Generator().manual_seed(31)).bfloat16()
pack = _local_patch(ids, shape, (1, 8, 8)).flatten()
patterns = (pack * 17 + pack // 8 * 13 + pack // 64) % len(hidden)
rope = Kandinsky6SRRoPE3D((16, 24, 24))(tuple(torch.arange(n) for n in shape), (1, 2, 2))
rope = _local_patch(rope, shape, (1, 8, 8)).reshape(1, -1, 1, 32, 2, 2)
prior = sliding_tile_mask(shape[0], shape[1] // 8, shape[2] // 8, (11, 7, 7), torch.device("cpu"))

attn = SimpleNamespace(num_heads=1, out_layer=nn.Identity())
intermediate = {}
for i, role in enumerate(("query", "key", "value")):
    linear = nn.Linear(1792, 64, dtype=torch.bfloat16)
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
    intermediate.update(q=q, k=k, mask=mask, sdpa=bf16)
    return expected.transpose(1, 2)

with torch.no_grad():
    expected = Kandinsky6SRAttnProcessor()(attn, hidden[patterns][None], rope,
                                           {"sta_mask": prior, "threshold": 0.8})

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
