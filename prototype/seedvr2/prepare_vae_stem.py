"""Extract the stem or encoder stages from the pinned SeedVR2 ema_vae_fp16.safetensors.

Source SHA-256 20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1.
"""
import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save

# configs_3b/main.yaml scales the deterministic posterior mode with this scalar.
SCALING_FACTOR = 0.9152


def copy_pair(file, tensors, prefix, shape):
    for field, dims in (("weight", shape), ("bias", (shape[0],))):
        key = f"{prefix}.{field}"
        tensor = file.get_tensor(key)
        if tensor.shape != dims or tensor.dtype != torch.float16:
            raise ValueError(f"expected FP16 {key} {dims}, got {tensor.dtype} {tuple(tensor.shape)}")
        tensors["vae." + key] = tensor.bfloat16()


def copy_residual(file, tensors, prefix, cin, cout):
    for layer, channels in ((1, cin), (2, cout)):
        copy_pair(file, tensors, f"{prefix}.norm{layer}", (channels,))
        copy_pair(file, tensors, f"{prefix}.conv{layer}", (cout, channels, 3, 3, 3))
    if cin != cout:
        copy_pair(file, tensors, f"{prefix}.conv_shortcut", (cout, cin, 1, 1, 1))
        key = f"vae.{prefix}.conv_shortcut.weight"
        tensors[key] = tensors[key].reshape(cout, cin)


def convert(source, output, level0=False, encoder=False):
    tensors = {}
    with safe_open(source, framework="pt", device="cpu") as file:
        def pair(name, shape):
            copy_pair(file, tensors, f"encoder.{name}", shape)

        pair("conv_in", (128, 3, 3, 3, 3))
        # gfx1201 loads eight input channels per vector.
        padded = torch.zeros(128, 8, 3, 3, 3, dtype=torch.bfloat16)
        padded[:, :3] = tensors["vae.encoder.conv_in.weight"]
        tensors["vae.encoder.conv_in.weight"] = padded

        widths = (128, 256, 512, 512) if encoder else (128,) if level0 else ()
        cin = 128
        for i, cout in enumerate(widths):
            prefix = f"down_blocks.{i}"
            copy_residual(file, tensors, f"encoder.{prefix}.resnets.0", cin, cout)
            copy_residual(file, tensors, f"encoder.{prefix}.resnets.1", cout, cout)
            if i < 3:
                pair(f"{prefix}.downsamplers.0.conv", (cout, cout, 3 if i else 1, 3, 3))
                if not i:
                    key = f"vae.encoder.{prefix}.downsamplers.0.conv.weight"
                    tensors[key] = tensors[key].squeeze(2)
            cin = cout
        if encoder:
            copy_residual(file, tensors, "encoder.mid_block.resnets.0", 512, 512)
            prefix = "mid_block.attentions.0"
            pair(f"{prefix}.group_norm", (512,))
            for linear in ("to_q", "to_k", "to_v", "to_out.0"):
                pair(f"{prefix}.{linear}", (512, 512))
            copy_residual(file, tensors, "encoder.mid_block.resnets.1", 512, 512)
            pair("conv_norm_out", (512,))
            pair("conv_out", (32, 512, 3, 3, 3))
            tensors["vae.scaling_factor"] = torch.tensor([SCALING_FACTOR], dtype=torch.float32)
    with output.open("xb") as file:
        file.write(save(tensors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--level0", action="store_true")
    stage.add_argument("--encoder", action="store_true")
    args = parser.parse_args()
    convert(args.source, args.output, args.level0, args.encoder)
