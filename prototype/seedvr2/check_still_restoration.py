"""Compare one square x2 restoration tile to a streamed, raw-weight CPU reference."""
import argparse
import ctypes
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

from prototype.imagesr.check_vae import Param
from prototype.seedvr2.check_block0_input import reference_timestep
from prototype.seedvr2.check_mmrope import geometry
from prototype.seedvr2.check_nadit_blocks import reference_block
from prototype.seedvr2.check_patch_input import launch
from prototype.seedvr2.check_vae_encoder import reference_latent
from prototype.seedvr2.check_vae_roundtrip import decode
from prototype.seedvr2.prepare_block0_input import fixed_positive


def reference(checkpoint, positive, encoder, decoder, kernels, source, blocks, seed):
    image = Image.open(source).convert("RGB")
    width, height = image.size
    if width != height or width % 8:
        raise ValueError("expected a square input covering one 16-aligned output tile at x2")
    axis = width // 8
    voxels = 4 * axis * axis
    x = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).view(height, width, 3)
    x = F.interpolate(x.permute(2, 0, 1)[None].float() / 255, scale_factor=2, mode="bicubic", align_corners=False)
    x = (2 * x[0].clamp(0, 1) - 1).bfloat16()
    with safe_open(encoder, framework="pt") as raw:
        lq = reference_latent(raw, x, torch.bfloat16)
    shape = lq.shape
    noise = torch.empty(voxels, 16, dtype=torch.bfloat16)
    # Share only the specified Radiance Philox stream with the runtime.
    launch(ctypes.CDLL(str(kernels.resolve())), "randn_lanes",
           [torch.tensor([1], dtype=torch.int32), torch.tensor([seed & 0xffffffff, seed >> 32], dtype=torch.int64).int(),
            torch.tensor([0], dtype=torch.int32), torch.tensor([0, voxels], dtype=torch.int32), noise],
           [Param.parse(p) for p in (f"M={voxels}", "n=16", f"stride={voxels}", "dtype=bf16")])
    noise = noise.view(shape)
    features = torch.cat([noise, lq, torch.ones_like(lq[..., :1])], dim=-1)
    patches = features.reshape(axis, 2, axis, 2, 33).permute(0, 2, 1, 3, 4).reshape(axis * axis, 132)
    with safe_open(checkpoint, framework="pt") as raw:
        def weight(name):
            return raw.get_tensor(name).bfloat16()

        time = reference_timestep({k: raw.get_tensor(k) for k in raw.keys() if k.startswith("emb_in.")})
        streams = {"vid": F.linear(patches.float(), weight("vid_in.proj.weight").float(),
                                   weight("vid_in.proj.bias").float()).bfloat16(),
                   "txt": F.linear(fixed_positive(positive), weight("txt_in.weight"), weight("txt_in.bias"))}
        # A square normalises to 60x60 patches before the pinned three-way split.
        # The shifted layout clips the first 20-patch span at its midpoint.
        boundaries = [[0, *range(start, axis, 20), axis] for start in (20, 10 if axis > 20 else 20)]
        layouts = [geometry(cuts, cuts) for cuts in boundaries]
        for i in range(blocks):
            with safe_open(checkpoint, framework="pt") as layer:
                tensors = {k: layer.get_tensor(k) for k in layer.keys() if k.startswith(f"blocks.{i}.")}
            streams = reference_block(tensors, i, streams, time, layouts[i % 2], None, False)
            del tensors
        hidden = streams["vid"]
        v = hidden / (hidden.square().mean(-1, keepdim=True) + 1e-5).sqrt()
        v = v * weight("vid_out_norm.weight") * (time[1::6] + weight("vid_out_ada.out_scale"))
        v = v + (time[::6] + weight("vid_out_ada.out_shift"))
        v = F.linear(v, weight("vid_out.proj.weight"), weight("vid_out.proj.bias"))
        v = v.reshape(axis, axis, 2, 2, 16).permute(0, 2, 1, 3, 4).reshape(shape)
    with safe_open(decoder, framework="pt") as raw:
        rgb = decode(raw, noise - v)
    # RestorationDriver blends and rounds normalised BF16 RGB in FP32.
    return ((rgb.float() * 0.5 + 0.5).clamp(0, 1) * 255).round().byte()


def check(checkpoint, positive, encoder, decoder, kernels, source, output, blocks, seed):
    expected = reference(checkpoint, positive, encoder, decoder, kernels, source, blocks, seed)
    result = Image.open(output).convert("RGB")
    assert result.size == (expected.shape[1], expected.shape[0])
    actual = torch.frombuffer(bytearray(result.tobytes()), dtype=torch.uint8).reshape_as(expected)
    error = (actual.float() - expected.float()).abs()
    print(f"{blocks}-block RGB8 MAE {error.mean():.6f}, max {int(error.max())}, exact {int((error == 0).sum())}/{error.numel()}")
    assert error.mean() < 1 and error.max() <= 8


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "positive", "encoder", "decoder", "kernels", "source", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--blocks", type=int, choices=(1, 32), required=True)
    p.add_argument("--seed", type=int, required=True)
    check(**vars(p.parse_args()))
