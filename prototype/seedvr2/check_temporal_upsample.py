"""Check a fresh clip's first learned decoder upsample against the pinned Upsample3D."""
import argparse
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from prototype.seedvr2.check_vae_encoder import compare
from prototype.seedvr2.check_vae_stem import causal_conv, rounded_params
from prototype.seedvr2.prepare_vae_decoder import copy_upsample


def check(source, driver, model, home, fixture):
    # Independent feature injection before the learned 2x2x2 projection, THWC.
    features = torch.randn(5, 2, 3, 512, generator=torch.Generator().manual_seed(641))
    features = (features + torch.arange(5)[:, None, None, None]).bfloat16()
    (fixture / "features.bf16").write_bytes(features.view(torch.int16).numpy().tobytes())
    subprocess.run([driver, model, home, fixture, "--temporal-upsample"], check=True)
    prefix = "decoder.up_blocks.0.upsamplers.0"
    with safe_open(source, framework="pt", device="cpu") as weights:
        def reference(dtype):
            projection = rounded_params(weights, prefix + ".upscale_conv", dtype)
            kernel = rounded_params(weights, prefix + ".conv", dtype)
            projected = F.conv3d(features.permute(3, 0, 1, 2)[None].float(), *projection)[0].to(dtype)
            # Upsample3D unfolds (dy dx dt c) channels. remove_head keeps indices [0,2,3,...].
            expanded = (projected.reshape(2, 2, 2, 512, 5, 2, 3)
                        .permute(3, 4, 2, 5, 0, 6, 1).reshape(512, 10, 4, 6))
            kept = torch.cat((expanded[:, :1], expanded[:, 2:]), dim=1)
            output = causal_conv(kept, *kernel).to(dtype).permute(1, 2, 3, 0)
            return output, expanded, kept, kernel

        expected, expanded, kept, kernel = reference(torch.bfloat16)
        fp16 = reference(torch.float16)[0]
    full = None
    for n in (5, 3, 1):
        length = 2 * n - 1
        result = torch.frombuffer(bytearray((fixture / f"up-{n}.bf16").read_bytes()), dtype=torch.bfloat16)
        result = result.reshape(length, 4, 6, 512)
        compare(f"{n} input frames, {length} output frames vs BF16", result, expected[:length], 0.001)
        if full is None:
            full = result
            compare("9 output frames vs pinned FP16 weights", result, fp16, 0.008)
        else:
            assert torch.equal(result, full[:length])
    # The fixture distinguishes discarding phase zero and replicating zero-valued history.
    wrong_phase = causal_conv(expanded[:, 1:], *kernel)[:, 0]
    wrong_pad = F.conv3d(F.pad(kept[:, :1].float(), (1, 1, 1, 1, 2, 0))[None], *kernel)[0, :, 0]
    first = expected[0].permute(2, 0, 1).float()
    for wrong in (wrong_phase, wrong_pad):
        assert (first - wrong).square().mean() > 0.01 * first.square().mean()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("convert").add_argument("shard", type=Path)
    run = subs.add_parser("verify")
    run.add_argument("driver", type=Path)
    run.add_argument("model", type=Path)
    run.add_argument("home")
    run.add_argument("fixture", type=Path)
    args = parser.parse_args()
    if args.action == "convert":
        tensors = {}
        with safe_open(args.source, framework="pt", device="cpu") as file:
            copy_upsample(file, tensors, 0, 512, 2, still=False)
        save_file(tensors, args.shard)
    else:
        check(args.source, args.driver, args.model, args.home, args.fixture)
