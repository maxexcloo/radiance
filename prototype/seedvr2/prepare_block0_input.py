"""Convert fixed one-step SeedVR2 3B conditioning and block-zero QKV weights."""
import argparse
import hashlib
import math
from io import BytesIO
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save

from prototype.seedvr2.block_schema import parameter_streams


POSITIVE_SHA256 = "fa07a14844314772266b66c3b95deb0027696d8fe7065721263db5176f45d799"


def weight(checkpoint, name, shape):
    tensor = checkpoint.get_tensor(name)
    if tensor.dtype != torch.float8_e4m3fn or tensor.shape != shape:
        raise ValueError(f"expected E4M3FN {name} with shape {shape}")
    return tensor.bfloat16()


def linear(checkpoint, x, name, width):
    return F.linear(x, weight(checkpoint, name + ".weight", (width, x.shape[-1])),
                    weight(checkpoint, name + ".bias", (width,)))


def timestep(checkpoint):
    # Uniform trailing at one step gives t=1000. The upstream embedding uses [sin, cos].
    phase = 1000 * torch.exp(-math.log(10000) * torch.arange(128, dtype=torch.float32) / 128)
    time = torch.cat((phase.sin(), phase.cos())).bfloat16()[None]
    time = F.silu(linear(checkpoint, time, "emb_in.proj_in", 2560))
    time = F.silu(linear(checkpoint, time, "emb_in.proj_hid", 2560))
    return linear(checkpoint, time, "emb_in.proj_out", 15360).reshape(2560, 2, 3)


def qkv_weights(checkpoint, time, index):
    shard = {}
    for branch in parameter_streams(index):
        prefix = f"dit.block{index}.{branch}"
        for i, mode in enumerate(("shift", "scale")):
            learned = weight(checkpoint, f"blocks.{index}.ada.{branch}.attn_{mode}", (2560,))
            affine = time[:, 0, i] + learned
            shard[f"{prefix}.{mode}"] = affine[None] if mode == "shift" else affine
        shard[f"{prefix}.qkv.weight"] = weight(checkpoint, f"blocks.{index}.attn.proj_qkv.{branch}.weight", (7680, 2560))
    return shard


def fixed_positive(positive):
    data = positive.read_bytes()
    if hashlib.sha256(data).hexdigest() != POSITIVE_SHA256:
        raise ValueError("expected pos_emb.pt from pinned runner f7362118")
    return torch.load(BytesIO(data), map_location="cpu", weights_only=True)


def convert(source, positive, output):
    text = fixed_positive(positive)
    with safe_open(source, framework="pt", device="cpu") as checkpoint:
        time = timestep(checkpoint)
        shard = {"dit.positive_hidden": linear(checkpoint, text, "txt_in", 2560)}
        shard.update(qkv_weights(checkpoint, time, 0))
    encoded = save(shard)
    with output.open("xb") as file:
        file.write(encoded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "positive", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    convert(args.source, args.positive, args.output)
