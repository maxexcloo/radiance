"""Stage one indexed visual block from the pinned Kandinsky checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

import torch
from safetensors.torch import load_file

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

HEADER_HASH = "eaa1b8b542d50ea15ff0993c05dc1168c9894842815241d6320e47de615132dc"


def load_slice(directory, prefix, filename, fetch=True):
    path = directory / filename
    if not path.exists():
        if not fetch:
            raise FileNotFoundError(path)
        raw_header = read_range(8, 60928)
        assert hashlib.sha256(raw_header).hexdigest() == HEADER_HASH
        header = json.loads(raw_header)
        items = {k: v for k, v in header.items() if k.startswith(prefix)}
        payload = bytearray()
        ranges = []
        for dtype in ("F32", "BF16"):
            entries = sorted((v["data_offsets"], v) for v in items.values() if v["dtype"] == dtype)
            start, end = entries[0][0][0], entries[-1][0][1]
            assert all(left[0][1] == right[0][0] for left, right in zip(entries, entries[1:]))
            offset = len(payload)
            data = read_range(60936 + start, end - start)
            ranges.append([60936 + start, 60936 + end, hashlib.sha256(data).hexdigest()])
            payload.extend(data)
            del data
            for (a, b), item in entries:
                item["data_offsets"] = [offset + a - start, offset + b - start]
        if filename != "block-1.safetensors":
            items["__metadata__"] = {"source": url, "byte_ranges": json.dumps(ranges)}
        header = json.dumps(items, sort_keys=True, separators=(",", ":")).encode()
        header += b" " * (-len(header) % 8)
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as out:
            out.write(len(header).to_bytes(8, "little"))
            out.write(header)
            out.write(payload)
        temp.replace(path)
    known = {"block-1.safetensors": "ab31752e23b1bf5ae761d9a0adfad4d941bda79425d0b7fdc147e4030fc0be7d",
             "dx.safetensors": "b2b55799b2a80a6b5901234396a2fed71b4747f5c58e897908189929781b1241"}
    if filename in known:
        with path.open("rb") as src:
            assert hashlib.file_digest(src, "sha256").hexdigest() == known[filename]
    else:
        with path.open("rb") as src:
            header = json.loads(src.read(int.from_bytes(src.read(8), "little")))
            metadata = header["__metadata__"]
            assert metadata["source"] == url
            for start, end, digest in json.loads(metadata["byte_ranges"]):
                assert hashlib.sha256(src.read(end - start)).hexdigest() == digest
            assert not src.read(1)
    return {k.removeprefix(prefix): v for k, v in load_file(path).items()}


def write_bf16(file, value):
    file.write(value.contiguous().bfloat16().view(torch.uint16).numpy().tobytes())


def pack(directory, index, weights):
    names = [f"self_attention.to_{role}.{attr}" for attr in ("weight", "bias") for role in ("query", "key", "value")]
    names += [f"self_attention.{role}_norm.weight" for role in ("query", "key")]
    names += [f"{module}.out_layer.{attr}" for module in ("self_attention", "visual_modulation")
              for attr in ("weight", "bias")]
    names += ["feed_forward.net.0.proj.weight", "feed_forward.net.2.weight"]
    path = directory / f"visual_block_{index}.bf16"
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as out:
        for name in names:
            write_bf16(out, weights[name])
    temp.replace(path)


def load_block(directory, index, fetch=True):
    if not 0 <= index < 32:
        raise ValueError("block index must be in [0, 31]")
    return load_slice(directory, f"visual_transformer_blocks.{index}.", f"block-{index}.safetensors", fetch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("index", type=int, choices=range(32))
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.directory.mkdir(parents=True, exist_ok=True)
    pack(args.directory, args.index, load_block(args.directory, args.index))
