"""Fetch the pinned SeedVR2 block-0 test tensors into a new directory."""
import argparse
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

MODEL = ("https://huggingface.co/numz/SeedVR2_comfyUI/resolve/"
         "09ced71023636e9bc8cdf9cdecfb2625d1e691e8/seedvr2_ema_3b_fp8_e4m3fn.safetensors")
POSITIVE = ("https://raw.githubusercontent.com/numz/ComfyUI-SeedVR2_VideoUpscaler/"
            "f7362118d67db1045f4374428a0f5c814c7d0b7a/pos_emb.pt")


def read_range(start, end):
    # Distinguish ranges in CDN caches and refuse a whole-file response before reading it.
    request = Request(f"{MODEL}?block0={start}-{end}", headers={"Range": f"bytes={start}-{end}"})
    with urlopen(request, timeout=90) as response:
        if response.status != 206 or response.headers["Content-Range"] != f"bytes {start}-{end}/3391544696":
            raise ValueError("expected a byte range from the pinned 3B checkpoint")
        data = response.read(end - start + 1)
        if len(data) != end - start + 1:
            raise ValueError("incomplete SeedVR2 tensor range")
        return data


def fetch_into(directory):
    size, = struct.unpack("<Q", read_range(0, 7))
    header = json.loads(read_range(8, size + 7))
    names = [f"{p}.{suffix}" for p in ("emb_in.proj_in", "emb_in.proj_hid", "emb_in.proj_out",
                                       "txt_in", "vid_in.proj") for suffix in ("weight", "bias")]
    for branch in ("vid", "txt"):
        names.extend([f"blocks.0.attn.proj_qkv.{branch}.weight", f"blocks.0.ada.{branch}.attn_shift",
                      f"blocks.0.ada.{branch}.attn_scale"])
    names.append("blocks.0.attn.rope.rope.freqs")
    names.extend(f"blocks.0.attn.norm_{qk}.{branch}.weight"
                 for qk in ("q", "k") for branch in ("vid", "txt"))
    local, ranges, offset = {}, [], 0
    for name in sorted(names, key=lambda key: header[key]["data_offsets"][0]):
        tensor = header[name]
        start, stop = tensor["data_offsets"]
        local[name] = dict(tensor, data_offsets=[offset, offset + stop - start])
        offset += stop - start
        if ranges and ranges[-1][1] == start:
            ranges[-1][1] = stop
        else:
            ranges.append([start, stop])
    encoded = json.dumps(local, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    with (directory / "source.safetensors").open("xb") as out:
        out.write(struct.pack("<Q", len(encoded)) + encoded)
        for start, stop in ranges:
            for pos in range(start, stop, 8 << 20):
                out.write(read_range(size + 8 + pos, size + 7 + min(stop, pos + (8 << 20))))
    with urlopen(POSITIVE, timeout=60) as response:
        data = response.read(595101)
    if len(data) != 595100:
        raise ValueError("incomplete positive embedding")
    (directory / "pos_emb.pt").write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    if directory.exists():
        raise FileExistsError(directory)
    with TemporaryDirectory(dir=directory.parent) as scratch:
        staged = Path(scratch) / "fixture"
        staged.mkdir()
        fetch_into(staged)
        staged.rename(directory)
