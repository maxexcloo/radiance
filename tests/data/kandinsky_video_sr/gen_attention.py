"""Regenerate attention.bin from block 0, head 0 of the pinned MIT model (under 1 MiB transferred).

Pass the Diffusers transformer source identified by gen_golden.py.
"""
import ast
import hashlib
import json
import math
import struct
import sys
import urllib.request
from pathlib import Path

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
    "_local_patch", "sliding_tile_mask", "nabla_block_mask", "get_freqs", "apply_rotary", "Kandinsky6SRRoPE3D"}]
exec(compile(module, sys.argv[1], "exec"))

header_size, = struct.unpack("<Q", read_range(0, 8))
assert header_size == 60928
header = json.loads(read_range(8, header_size))
def tensor(name, shape, dtype):
    item = header[f"visual_transformer_blocks.0.self_attention.{name}"]
    start, end = item["data_offsets"]
    assert item["shape"] == list(shape)
    assert item["dtype"] == {torch.float32: "F32", torch.bfloat16: "BF16"}[dtype]
    size = (end - start) * 64 // shape[0]
    return torch.frombuffer(bytearray(read_range(8 + header_size + start, size)), dtype=dtype).reshape(64, *shape[1:])

shape = (1, 8, 64)
ids = torch.arange(math.prod(shape)).reshape(shape)
generator = torch.Generator().manual_seed(31)
hidden = torch.randn(32, 1792, generator=generator).bfloat16()
patterns = (ids * 17 + ids // 8 * 13 + ids // 64) % len(hidden)
rope = Kandinsky6SRRoPE3D((16, 24, 24))(tuple(torch.arange(n) for n in shape), (1, 2, 2))
qkv = []
for role in ("query", "key", "value"):
    weight = tensor(f"to_{role}.weight", (1792, 1792), torch.bfloat16)
    bias = tensor(f"to_{role}.bias", (1792,), torch.bfloat16)
    projected = nn.functional.linear(hidden, weight, bias)
    x = projected[patterns].unsqueeze(-2)
    if role != "value":
        norm = tensor(f"{role}_norm.weight", (64,), torch.float32)
        x = nn.functional.rms_norm(x.float(), (64,), norm).bfloat16()
        x = apply_rotary(x, rope)
    qkv.append(_local_patch(x, shape, (1, 8, 8)).reshape(1, 1, -1, 64))
q, k, v = qkv
prior = sliding_tile_mask(1, 1, 8, (11, 7, 7), torch.device("cpu"))
mask = nabla_block_mask(q, k, prior, thr=0.8).to_dense().bool()
visible = mask.repeat_interleave(64, -1).repeat_interleave(64, -2)
scores = q.float() @ k.float().transpose(-1, -2) / 8
def attention(scores):
    return (scores.softmax(-1) @ v.float()).bfloat16()

expected = attention(scores.masked_fill(~visible, -math.inf))
assert (~mask).any() and (mask & ~prior).any()
print("mask", mask.flatten(0, 1).int(), "unmasked max delta", (attention(scores) - expected).abs().max().item())
with sdpa_kernel(SDPBackend.MATH):
    bf16 = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=visible)
    empty = nn.functional.scaled_dot_product_attention(q[:, :, :64], k, v, attn_mask=visible[:, :, :64] & False)
assert torch.count_nonzero(empty) == 0
print("BF16 SDPA vs rounded FP32 max delta", (bf16 - expected).abs().max().item())

# For this ten-way tie the CPU reference sorts in key order. Longer ties can
# be permuted by Torch's default unstable sort.
ties = torch.zeros(1, 1, 640, 64, dtype=torch.bfloat16)
sta = sliding_tile_mask(1, 1, 10, (11, 7, 7), torch.device("cpu"))
edge = nabla_block_mask(ties, ties, sta, thr=0.8).to_dense()[0, 0, -1]
assert edge.tolist() == [0] + [1] * 9

with Path(__file__).with_name("attention.bin").open("wb") as out:
    out.write(mask.byte().numpy().tobytes())
    for array in (*qkv, expected, bf16):
        out.write(array.contiguous().view(torch.uint16).numpy().astype("<u2").tobytes())
