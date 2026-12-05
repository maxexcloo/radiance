"""Convert the 3B FP8 visual head at checkpoint revision 09ced710.

The one-step converter supplies timestep(checkpoint), the BF16 embedding at t=1000.
"""
import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save


def convert(source, time, output):
    if time.shape != (2560, 2, 3) or time.dtype != torch.bfloat16:
        raise ValueError("expected the BF16 t=1000 embedding in [channel, layer, shift/scale/gate] order")
    with safe_open(source, framework="pt", device="cpu") as f:
        def weight(key, shape):
            raw = f.get_tensor(key)
            if raw.shape != shape or raw.dtype != torch.float8_e4m3fn:
                raise ValueError(f"expected E4M3FN {key} with shape {shape}")
            return raw.bfloat16()

        # The final AdaSingle reuses emb_repeat_0_vid cached by the first attention layer.
        shift = time[:, 0, 0] + weight("vid_out_ada.out_shift", (2560,))
        scale = time[:, 0, 1] + weight("vid_out_ada.out_scale", (2560,))
        w = weight("vid_out.proj.weight", (64, 2560))
        b = weight("vid_out.proj.bias", (64,))
        # NaPatchOut emits [dy, dx, c]; d2s3d reads [c, dy, dx]. Reorder both output axes.
        tensors = {
            "dit.vid_out.norm": weight("vid_out_norm.weight", (2560,)),
            "dit.vid_out.scale": scale,
            "dit.vid_out.shift": shift[None],
            "dit.vid_out.weight": w.reshape(4, 16, 2560).transpose(0, 1).reshape(64, 2560),
            "dit.vid_out.bias": b.reshape(4, 16).T.reshape(64),
        }
    with output.open("xb") as f:
        f.write(save(tensors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "timestep", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    convert(args.source, load_file(args.timestep)["timestep_1000"], args.output)
