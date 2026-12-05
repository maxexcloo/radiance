"""Print the fixture hashes from the pinned Diffusers functions on CPU."""
import ast
import hashlib
import math
import sys
from pathlib import Path

import torch
from torch import Tensor
from torch.nn.attention.flex_attention import BlockMask

# Pass src/diffusers/models/transformers/transformer_kandinsky6_sr.py from
# huggingface/diffusers at 95f9b8925c34469ccac829866d7ad4e3fca1bd89.
source = Path(sys.argv[1]).read_bytes()
assert hashlib.sha256(source).hexdigest() == "d8fb5449220d2a6a5722aa741290aae6950a6701c6d7db17190aebff934a5143"
module = ast.parse(source)
module.body = [f for f in module.body if isinstance(f, ast.FunctionDef) and
               f.name in {"_local_patch", "_local_merge", "sliding_tile_mask", "nabla_block_mask"}]
exec(compile(module, sys.argv[1], "exec"))

def digest(values):
    result = 14695981039346656037
    for value in values.flatten().tolist():
        result = ((result ^ int(value)) * 1099511628211) % 2**64
    return hex(result)

torch.set_num_threads(1)
shape = (7, 40, 48)
group = (1, 8, 8)
ids = torch.arange(math.prod(shape)).reshape(shape)
pack = _local_patch(ids, shape, group)
print("gather", digest(pack))
assert torch.equal(_local_merge(pack, shape, group), ids)
prior = sliding_tile_mask(7, 5, 6, (11, 7, 7), torch.device("cpu"))
print("prior", digest(prior), prior.sum().item())

# Coordinate channels change within each block, across both heads and across frames.
channel = torch.arange(128)
def sample(multiplier):
    seed = (ids[..., None] + 1) * (channel + multiplier) + channel ** 2
    v = (((seed * seed + 97 * seed) % 65521) % 257).float() / 64 - 2
    return _local_patch(v, shape, group).reshape(1, -1, 2, 64).transpose(1, 2)

mask = nabla_block_mask(sample(5), sample(12), prior, thr=0.8).to_dense()
for head in mask[0]:
    print("selected", digest(head), head.sum().item())
