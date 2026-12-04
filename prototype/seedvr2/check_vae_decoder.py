"""Replay a still DECODE pass with an injected BF16 latent and the pinned decoder weights."""
import argparse
import ctypes
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from prototype.seedvr2.check_patch_input import launch, replay_ops, resolve_params
from prototype.seedvr2.check_vae_encoder import (
    attention,
    compare,
    native_frame,
    norm_silu,
    residual,
)
from prototype.seedvr2.check_vae_stem import causal_conv, rounded_params


def shuffle(file, prefix, x, st):
    ch, h, w = x.shape
    weight, bias = rounded_params(file, prefix + ".upscale_conv", x.dtype)
    packed = F.conv3d(x[None, :, None].float(), weight, bias)[0].to(x.dtype)
    # (y, x, t, c) channels unfold into (t, h*y, w*x). A fresh clip keeps frame zero and drops frame one.
    clip = packed.reshape(2, 2, st, ch, h, w).permute(3, 2, 4, 0, 5, 1).reshape(ch, st, h * 2, w * 2)
    kept = torch.cat([clip[:, :1], clip[:, st:]], dim=1)
    if st == 2:
        assert not torch.equal(kept, clip[:, 1:])
    return kept


def upsample(file, prefix, x, st):
    kept = shuffle(file, prefix, x, st)
    return causal_conv(kept, *rounded_params(file, prefix + ".conv", x.dtype))[:, 0].to(x.dtype)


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
    ops += ["group_norm", "gemm_nt_bias", "gemm_nt_bias", "gemm_nt_bias", "attn_dense", "gemm_nt_bias", "add"]
    ops += ["group_norm", "silu", "conv3d_ndhwc"] * 2
    schedule = [(name, rows) for name in ops]
    extent = rows
    for i in range(4):
        if i in (2, 3):
            schedule.append(("gemm_nt_bias", extent))
        schedule.extend((name, extent) for name in ["group_norm", "silu", "conv3d_ndhwc"] * 6)
        if i == 3:
            break
        schedule.extend([("gemm_nt_bias", extent), ("d2s3d", extent), ("conv3d_ndhwc", 4 * extent)])
        extent *= 4

    schedule.extend((name, extent) for name in ["group_norm", "silu", "conv3d_ndhwc"])

    class IssueRows:
        def __init__(self):
            self.pending = iter(schedule)

        def __getitem__(self, key):
            name, size = next(self.pending)
            assert name == key
            return size, 3 * size // 2

    names, issued = replay_ops(lines, library, weights, {"dit.denoised_latent": latent}, IssueRows())
    assert issued == [name for name, _ in schedule] and names["vae.decoder.grid"].tolist() == [1, h, w]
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
        expected = residual(file, prefix, expected)
        fp16 = residual(file, prefix, fp16)
        compare(prefix + " vs BF16 reference", actual, expected, 0.0015)
        compare(prefix + " vs FP16 reference", actual, fp16, 0.012)

        assert names["vae.decoder.mid_block.frame_bounds"].tolist() == [0, rows]
        attn = "decoder.mid_block.attentions.0"
        expected = attention(file, expected, attn)
        fp16 = attention(file, fp16, attn)
        prefix = "decoder.mid_block.resnets.1"
        attended = native_frame(names, "decoder.mid_block.t6", h, w)
        compare(attn, attended, expected, 0.002)
        compare(attn + " local", attended, attention(file, actual, attn), 0.002)
        output = names[f"vae.{prefix}.out2"]
        assert output[rows:].count_nonzero() == 0
        actual = native_frame(names, prefix + ".out2", h, w)
        expected = residual(file, prefix, expected)
        fp16 = residual(file, prefix, fp16)
        compare(prefix + " vs BF16 reference", actual, expected, 0.004)
        compare(prefix + " vs FP16 reference", actual, fp16, 0.015)

        height, width = h, w
        for i in range(4):
            for j in range(3):
                prefix = f"decoder.up_blocks.{i}.resnets.{j}"
                expected = residual(file, prefix, expected)
                fp16 = residual(file, prefix, fp16)
                actual = native_frame(names, prefix + ".out2", height, width)
                compare(prefix, actual, expected, 0.01)
            if i == 3:
                break
            prefix = f"decoder.up_blocks.{i}.upsamplers.0"
            st = 2 if i < 2 else 1
            shuffled = shuffle(file, prefix, actual, st)[:, 0]
            expected = upsample(file, prefix, expected, st)
            fp16 = upsample(file, prefix, fp16, st)
            height, width = height * 2, width * 2
            assert names[f"vae.{prefix}.grid"].tolist() == [1, height, width]
            compare(prefix + " shuffled", native_frame(names, prefix + ".shuffled", height, width), shuffled, 0.0007)
            actual = native_frame(names, prefix + ".output", height, width)
            compare(prefix, actual, expected, 0.012)
            compare(prefix + " vs FP16 reference", actual, fp16, 0.025)

        def rgb(frame):
            act = norm_silu(file, "decoder.conv_norm_out", frame)
            return causal_conv(act[:, None], *rounded_params(file, "decoder.conv_out", frame.dtype))[:, 0].to(frame.dtype)

        assert (height, width) == (16, 32)
        actual = native_frame(names, "decoder.rgb", height, width)
        compare("decoder RGB vs BF16 reference", actual, rgb(expected), 0.01)
        compare("decoder RGB vs FP16 reference", actual, rgb(fp16), 0.012)
        output = names["vae.decoder.rgb"][:height * width]
        assert names["vae.decoder.rgb"][height * width:].count_nonzero() == 0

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
        for name, tensor in (("latent", latent), ("decoded", output)):
            (fixture_dir / f"{name}.bf16").write_bytes(tensor.contiguous().view(torch.uint16).numpy().tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "shard", "libref", "trace", "plugin"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fixture-dir", type=Path)
    check(**vars(parser.parse_args()))
