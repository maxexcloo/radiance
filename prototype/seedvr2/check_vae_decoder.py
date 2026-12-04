"""Replay a still DECODE pass with an injected BF16 latent and the pinned decoder weights."""
import argparse
import ctypes
import subprocess
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from prototype.seedvr2.check_patch_input import launch, replay_ops, resolve_params
from prototype.seedvr2.check_vae_encoder import compare, residual
from prototype.seedvr2.check_vae_stem import causal_conv, rounded_params


def check(source, shard, libref, trace, plugin, fixture_dir=None):
    h, w, cap = 2, 4, 12
    rows = h * w
    # The denoised-latent boundary is injected directly. No sampler runs in this fixture.
    latent = torch.randn(rows, 16, generator=torch.Generator().manual_seed(384)).bfloat16()
    command = [trace, plugin, "--decode", "3", "2", "16", "32"]
    lines = subprocess.check_output(command, text=True).splitlines()
    for cap_arg, patches in (("1", "2"), ("3", "1")):
        rejected = subprocess.run([trace, plugin, "--decode", cap_arg, patches, "16", "32"],
                                  check=False, capture_output=True, text=True)
        assert rejected.returncode and "patch count" in rejected.stderr
        assert "issue\t" not in rejected.stdout and "upload\t" not in rejected.stdout

    library = ctypes.CDLL(str(libref.resolve()))
    weights = load_file(shard)
    ops = ["scale", "conv3d_ndhwc"] + ["group_norm", "silu", "conv3d_ndhwc"] * 2
    names, issued = replay_ops(lines, library, weights, {"dit.denoised_latent": latent},
                               dict.fromkeys(ops, (rows, cap)))
    assert issued == ops and names["vae.decoder.grid"].tolist() == [1, h, w]
    expected_latent = (latent.float() / 0.9152).bfloat16()
    scaled = names["vae.decoder.unscaled_latent"]
    torch.testing.assert_close(scaled[:rows], expected_latent, rtol=0, atol=0)
    assert scaled[rows:].count_nonzero() == 0
    premature = latent * torch.tensor(1 / 0.9152, dtype=torch.bfloat16)
    differences = (premature != expected_latent).sum().item()
    assert differences > 0
    print(f"Inverse scale: all {latent.numel()} values match division rounded to BF16; "
          f"rounding the reciprocal to BF16 first changes {differences} values")

    with safe_open(source, framework="pt", device="cpu") as file:
        def reference_stem(tensor, dtype):
            clip = tensor.reshape(h, w, 16).permute(2, 0, 1)[:, None].to(dtype)
            return causal_conv(clip, *rounded_params(file, "decoder.conv_in", dtype))[:, 0].to(dtype)

        expected = reference_stem(expected_latent, torch.bfloat16)
        fp16 = reference_stem((latent.float() / 0.9152).half(), torch.float16)
        stem = names["vae.decoder.stem"][:rows].view(h, w, 512).permute(2, 0, 1)
        compare("decoder.conv_in vs BF16 reference", stem, expected, 0.0006)
        compare("decoder.conv_in vs FP16 reference", stem, fp16, 0.008)

        prefix = "decoder.mid_block.resnets.0"
        output = names[f"vae.{prefix}.out2"]
        assert output[rows:].count_nonzero() == 0
        actual = output[:rows].view(h, w, 512).permute(2, 0, 1)
        compare(prefix + " vs BF16 reference", actual, residual(file, prefix, expected), 0.0015)
        compare(prefix + " vs FP16 reference", actual, residual(file, prefix, fp16), 0.012)

        # Distinct frames distinguish two copies of the initial frame from zero or symmetric time padding.
        first = expected_latent.view(h, w, 16)[:, :2, :].permute(2, 0, 1)
        clip = torch.stack([first, -first, first.flip(-1)], dim=1)
        packed = clip.permute(1, 2, 3, 0).contiguous().view(cap, 16)
        probe = torch.empty(cap, 512, dtype=torch.bfloat16)
        conv = next(line for line in lines if line.startswith("op\t") and "\tconv3d_ndhwc\t" in line)
        launch(library, "conv3d_ndhwc", [packed, weights["vae.decoder.conv_in.weight"],
               weights["vae.decoder.conv_in.bias"], torch.tensor([3, 2, 2], dtype=torch.int32), None, probe],
               resolve_params(conv.split("\t")[3:], cap, cap))
        target = causal_conv(clip, *rounded_params(file, "decoder.conv_in")).bfloat16()
        compare("three-frame causal decoder stem", probe, target.permute(1, 2, 3, 0).reshape_as(probe), 0.0006)

    if fixture_dir:
        for name, tensor in (("latent", latent), ("mid0", output[:rows])):
            (fixture_dir / f"{name}.bf16").write_bytes(tensor.contiguous().view(torch.uint16).numpy().tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "shard", "libref", "trace", "plugin"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fixture-dir", type=Path)
    check(**vars(parser.parse_args()))
