"""Extract the decoder weights from ema_vae_fp16.safetensors."""
import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save

from prototype.seedvr2.prepare_vae_stem import SCALING_FACTOR, copy_pair, copy_residual


def copy_upsample(file, tensors, level, channels, temporal_ratio, *, still):
    prefix = f"decoder.up_blocks.{level}.upsamplers.0"
    copy_pair(file, tensors, prefix + ".conv", (channels, channels, 3, 3, 3))
    copy_pair(file, tensors, prefix + ".upscale_conv", (channels * 4 * temporal_ratio, channels, 1, 1, 1))
    # Source (dy, dx, dt, c) -> d2s3d (c, dt, dy, dx). A still only needs phase zero.
    for field in ("weight", "bias"):
        key = f"vae.{prefix}.upscale_conv.{field}"
        tensor = tensors[key].reshape(2, 2, temporal_ratio, channels, -1)
        if still:
            tensor = tensor[:, :, :1]
        reordered = tensor.permute(3, 2, 0, 1, 4).reshape(-1, tensor.shape[-1]).contiguous()
        tensors[key] = reordered if field == "weight" else reordered.flatten()


def convert(source, output, *, temporal=False):
    tensors = {"vae.inverse_scaling_factor": torch.tensor([1.0 / SCALING_FACTOR], dtype=torch.float32)}
    with safe_open(source, framework="pt", device="cpu") as file:
        copy_pair(file, tensors, "decoder.conv_in", (512, 16, 3, 3, 3))
        for block in (0, 1):
            copy_residual(file, tensors, f"decoder.mid_block.resnets.{block}", 512, 512)
        prefix = "decoder.mid_block.attentions.0"
        copy_pair(file, tensors, f"{prefix}.group_norm", (512,))
        for linear in ("to_q", "to_k", "to_v", "to_out.0"):
            copy_pair(file, tensors, f"{prefix}.{linear}", (512, 512))
        cin = 512
        for i, ch in enumerate((512, 512, 256, 128)):
            for j in range(3):
                copy_residual(file, tensors, f"decoder.up_blocks.{i}.resnets.{j}", cin, ch)
                cin = ch
            if i == 3:
                break
            st = 2 if i < 2 else 1
            copy_upsample(file, tensors, i, ch, st, still=not temporal)
        copy_pair(file, tensors, "decoder.conv_norm_out", (128,))
        copy_pair(file, tensors, "decoder.conv_out", (3, 128, 3, 3, 3))
    with output.open("xb") as file:
        file.write(save(tensors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--temporal", action="store_true", help="retain both learned temporal phases")
    args = parser.parse_args()
    convert(args.source, args.output, temporal=args.temporal)
