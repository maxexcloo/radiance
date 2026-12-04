"""Check all 32 block conversion schemas against a native trace using only the pinned source header."""
import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
from collections import Counter
from itertools import pairwise
from pathlib import Path

import torch

from prototype.seedvr2.block_schema import BLOCKS
from prototype.seedvr2.fetch_block0_fixture import MODEL_BYTES
from prototype.seedvr2.prepare_nadit_block import block_weights


class HeaderBlock:
    def __init__(self, tensors):
        self.tensors = tensors
        self.used = set()

    def get_tensor(self, name):
        desc = self.tensors[name]
        assert desc["dtype"] == "F8_E4M3"
        self.used.add(name)
        return torch.empty(desc["shape"], dtype=torch.float8_e4m3fn, device="meta")


def inspect(header, build):
    with header.open("rb") as file:
        length = file.read(8)
        size, = struct.unpack("<Q", length)
        assert size == 68240
        data = file.read(size)
    assert hashlib.sha256(length + data).hexdigest() == "69f4447a8e0de79f4c313ae8bec7c8e5a1a8811a047c754cbe4d077567d821f7"
    source = json.loads(data)
    # The trace records declarations and operands. Only dummy rotary planes are uploaded.
    trace = subprocess.check_output([build / "trace", build / "block.so", "--denoise", "59", "1", "16", "16"],
                                    input=bytes(128 * 42 * 4 * len(BLOCKS)), env={**os.environ,
                                    "SEEDVR2_FIRST_BLOCK": "0", "SEEDVR2_BLOCK_COUNT": str(len(BLOCKS))})
    declared, ids, buffers, maps = {}, {}, {}, {}
    ops, first_inputs, lookups = [], [], []
    for line in trace.decode().splitlines():
        record, *fields = line.split("\t")
        if record == "buffer":
            buffers[fields[0]] = fields[1]
        elif record == "map":
            name, source_name, index, count = fields
            assert name == source_name and (index, count) == ("-1", "0") and name not in maps
            maps[name] = source_name
        elif record == "weight":
            handle, name, dtype, *shape = fields
            assert name not in declared
            ids[handle] = name
            declared[name] = (dtype, tuple(map(int, shape)))
        elif record == "issue":
            form, handle, *_ = fields[2].split(",")
            first_inputs.append(buffers[handle] if form == "b" else None)
            ops.append([ids[v.split(",")[1]] for v in fields[2:] if v.startswith("w,")])
        elif record == "lookup":
            lookups.append(ids[fields[0]])
    assert maps.keys() == declared.keys()
    assert lookups == [f"dit.block{i}.rotary_coefficients" for i in BLOCKS]
    print("block raw_tensors raw_file_start raw_bytes converted_tensors converted_bytes native_ops")
    total_in = total_out = next_op = 0
    for i in BLOCKS:
        raw = {k: v for k, v in source.items() if k.startswith(f"blocks.{i}.")}
        checkpoint = HeaderBlock(raw)
        with torch.device("meta"):
            time = torch.empty((2560, 2, 3), dtype=torch.bfloat16)
            converted = block_weights(i, time, checkpoint, checkpoint, checkpoint)
        assert checkpoint.used == raw.keys()
        prefix = f"dit.block{i}."
        # An independent count of issued weight operands verifies both uses of every shared parameter.
        n_ops = 40 if i == 31 else 50
        usage = Counter(w for op in ops[next_op:next_op + n_ops] for w in op)
        usage[lookups[i]] += 1
        assert first_inputs[next_op] == (f"dit.block{i-1}.vid.output" if i else "dit.hidden")
        assert first_inputs[next_op + 4] == (f"dit.block{i-1}.txt.output" if i else "dit.txt_hidden")
        next_op += n_ops
        assert set(usage) == set(converted) == {k for k in declared if k.startswith(prefix)}
        for name, value in converted.items():
            assert value.is_meta
            dtype = {torch.float32: "f32", torch.bfloat16: "bf16"}[value.dtype]
            assert declared[name] == (dtype, tuple(value.shape))
            twice = i >= 10 and name != lookups[i]
            if i == 31:
                twice = name.removeprefix(prefix) in ("all.qkv.weight", "all.qk_gain", "all.out.weight", "all.out.bias")
            assert usage[name] == (2 if twice else 1), (name, usage[name])
        ranges = sorted(v["data_offsets"] for v in raw.values())
        assert all(a[1] == b[0] for a, b in pairwise(ranges))
        raw_bytes = ranges[-1][1] - ranges[0][0]
        assert raw_bytes == sum(math.prod(v["shape"]) for v in raw.values())
        out_bytes = sum(t.numel() * t.element_size() for t in converted.values())
        print(i, len(raw), 8 + size + ranges[0][0], raw_bytes, len(converted), out_bytes, n_ops)
        total_in += raw_bytes
        total_out += out_bytes
    assert next_op == len(ops)
    outer = {k: v for k, v in source.items() if not k.startswith("blocks.")}
    outer_bytes = sum(b - a for a, b in (v["data_offsets"] for v in outer.values()))
    assert total_in + outer_bytes + 8 + size == MODEL_BYTES
    print(f"Block payloads: {total_in} source bytes, {total_out} converted bytes, {len(declared)} mapped weights, "
          f"{len(ops)} native issues. Outer projections and conditioning: {len(outer)} tensors, {outer_bytes} source bytes.")

    return declared


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("header", type=Path)
    p.add_argument("build", type=Path)
    inspect(**vars(p.parse_args()))
