"""Fetch bounded tensor ranges for the pinned SeedVR2 still fixtures into a new directory."""
import argparse
import hashlib
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from prototype.seedvr2.block_schema import BLOCKS, parameter_streams

MODEL_BYTES = 3391544696
MODEL_SHA256 = "3bf1e43ebedd570e7e7a0b1b60d6a02e105978f505c8128a241cde99a8240cff"
MODEL = ("https://huggingface.co/numz/SeedVR2_comfyUI/resolve/"
         "09ced71023636e9bc8cdf9cdecfb2625d1e691e8/seedvr2_ema_3b_fp8_e4m3fn.safetensors")
SHARD_SHA256 = {
    1: "543d58662e732467bf8066b95fedb69d17e19f876742f9876eb15143b5f3833f",
    10: "070d6b8443eb1b6cc185a63e664eb758c8e0c6e65d7a70c9aa883c19e5c36ef1",
    31: "8aa62bdeb09b6047056513dad2c8b20570655a0f5b69dfeab97ec584bca2a0b0",
}
POSITIVE = ("https://raw.githubusercontent.com/numz/ComfyUI-SeedVR2_VideoUpscaler/"
            "f7362118d67db1045f4374428a0f5c814c7d0b7a/pos_emb.pt")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_range(start, end):
    # Distinguish ranges in CDN caches and refuse a whole-file response before reading it.
    request = Request(f"{MODEL}?block0={start}-{end}", headers={"Range": f"bytes={start}-{end}"})
    with urlopen(request, timeout=90) as response:
        if response.status != 206 or response.headers["Content-Range"] != f"bytes {start}-{end}/{MODEL_BYTES}":
            raise ValueError("expected a byte range from the pinned 3B checkpoint")
        data = response.read(end - start + 1)
        if len(data) != end - start + 1:
            raise ValueError("incomplete SeedVR2 tensor range")
        return data


def fetch_tensors(output, names, *, block=None):
    size, = struct.unpack("<Q", read_range(0, 7))
    if not 0 < size < 2 << 20:
        raise ValueError("unexpected SeedVR2 tensor header size")
    header = json.loads(read_range(8, size + 7))
    if block is not None:
        names = [name for name in header if name.startswith(f"blocks.{block}.")]
        if len(names) != 1 + 14 * len(parameter_streams(block)):
            raise ValueError(f"unexpected tensor count for block {block}")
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
    with output.open("xb") as out:
        out.write(struct.pack("<Q", len(encoded)) + encoded)
        for start, stop in ranges:
            for pos in range(start, stop, 8 << 20):
                out.write(read_range(size + 8 + pos, size + 7 + min(stop, pos + (8 << 20))))


def fetch_into(directory):
    names = [f"{p}.{suffix}" for p in ("emb_in.proj_in", "emb_in.proj_hid", "emb_in.proj_out",
                                       "txt_in", "vid_in.proj") for suffix in ("weight", "bias")]
    for branch in ("vid", "txt"):
        names.extend([f"blocks.0.attn.proj_qkv.{branch}.weight", f"blocks.0.ada.{branch}.attn_shift",
                      f"blocks.0.ada.{branch}.attn_scale"])
    names.append("blocks.0.attn.rope.rope.freqs")
    names.extend(f"blocks.0.attn.norm_{qk}.{branch}.weight"
                 for qk in ("q", "k") for branch in ("vid", "txt"))
    fetch_tensors(directory / "source.safetensors", names)
    with urlopen(POSITIVE, timeout=60) as response:
        data = response.read(595101)
    if len(data) != 595100:
        raise ValueError("incomplete positive embedding")
    (directory / "pos_emb.pt").write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--residual", action="store_true", help="fetch only output projections and attention gates")
    stage.add_argument("--feedforward", action="store_true", help="fetch the SwiGLU projections and Ada inputs per stream")
    stage.add_argument("--block", type=int, choices=BLOCKS, help="fetch one transformer block")
    args = parser.parse_args()
    directory = args.directory
    if directory.exists():
        raise FileExistsError(directory)
    with TemporaryDirectory(dir=directory.parent) as scratch:
        staged = Path(scratch) / "fixture"
        staged.mkdir()
        if args.block is not None:
            shard = staged / "source.safetensors"
            fetch_tensors(shard, None, block=args.block)
            if args.block in SHARD_SHA256:
                with shard.open("rb") as file:
                    if hashlib.file_digest(file, "sha256").hexdigest() != SHARD_SHA256[args.block]:
                        raise ValueError(f"block {args.block} shard digest mismatch")
        elif args.residual:
            names = [f"blocks.0.attn.proj_out.{branch}.{suffix}" for branch in ("vid", "txt")
                     for suffix in ("weight", "bias")]
            names.extend(f"blocks.0.ada.{branch}.attn_gate" for branch in ("vid", "txt"))
            fetch_tensors(staged / "source.safetensors", names)
        elif args.feedforward:
            names = [f"blocks.0.mlp.{branch}.{proj}.weight" for branch in ("vid", "txt")
                     for proj in ("proj_in_gate", "proj_in", "proj_out")]
            names.extend(f"blocks.0.ada.{branch}.mlp_{mode}" for branch in ("vid", "txt") for mode in ("scale", "shift", "gate"))
            fetch_tensors(staged / "source.safetensors", names)
        else:
            fetch_into(staged)
        staged.rename(directory)
