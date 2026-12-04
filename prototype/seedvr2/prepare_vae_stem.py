"""Extract the input convolution and optional first encoder level from the pinned SeedVR2 ema_vae_fp16.safetensors.

Source SHA-256 20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1.
"""
import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save


def convert(source, output, level0=False):
    tensors = {}
    with safe_open(source, framework="pt", device="cpu") as file:
        w = file.get_tensor("encoder.conv_in.weight")
        b = file.get_tensor("encoder.conv_in.bias")
        if level0:
            for block in range(2):
                prefix = f"encoder.down_blocks.0.resnets.{block}"
                for layer in ("norm1", "conv1", "norm2", "conv2"):
                    for field in ("weight", "bias"):
                        name = f"{prefix}.{layer}.{field}"
                        tensor = file.get_tensor(name)
                        shape = (128, 128, 3, 3, 3) if layer.startswith("conv") and field == "weight" else (128,)
                        if tensor.shape != shape or tensor.dtype != torch.float16:
                            raise ValueError(f"unexpected VAE tensor {name}: {tensor.shape} {tensor.dtype}")
                        tensors["vae." + name] = tensor.bfloat16()
            down = "encoder.down_blocks.0.downsamplers.0.conv"
            dw, db = (file.get_tensor(f"{down}.{k}") for k in ("weight", "bias"))
            if dw.shape != (128, 128, 1, 3, 3) or db.shape != (128,) or dw.dtype != b.dtype or db.dtype != b.dtype:
                raise ValueError("expected the spatial-only first VAE downsample")
            tensors[f"vae.{down}.weight"] = dw.squeeze(2).bfloat16()
            tensors[f"vae.{down}.bias"] = db.bfloat16()
    if w.shape != (128, 3, 3, 3, 3) or b.shape != (128,) or w.dtype != b.dtype or w.dtype != torch.float16:
        raise ValueError("expected the FP16 s8 VAE encoder RGB input convolution")
    # gfx1201's replicated-causal convolution loads eight BF16 channels at a time.
    padded = torch.zeros(128, 8, 3, 3, 3, dtype=torch.bfloat16)
    padded[:, :3] = w
    tensors.update({"vae.encoder.conv_in.weight": padded, "vae.encoder.conv_in.bias": b.bfloat16()})
    with output.open("xb") as file:
        file.write(save(tensors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--level0", action="store_true")
    args = parser.parse_args()
    convert(args.source, args.output, args.level0)
