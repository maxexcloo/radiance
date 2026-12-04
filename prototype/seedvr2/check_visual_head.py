"""Host visual-head fixture with a supplied post-transformer hidden tensor and pinned one-step embedding."""
import argparse
import math
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

from prototype.seedvr2.check_vae_encoder import compare
from prototype.seedvr2.check_vae_roundtrip import decode, rgb8


def reference_embedding(f):
    # TimeEmbedding uses diffusers' sin/cos order and three BF16 linears at t=1000.
    phase = (-math.log(10000.) * torch.arange(128, dtype=torch.float32) / 128).exp() * 1000
    t = torch.cat((phase.sin(), phase.cos()))[None].bfloat16()
    for layer in ("proj_in", "proj_hid", "proj_out"):
        w, b = (f.get_tensor(f"emb_in.{layer}.{key}").bfloat16() for key in ("weight", "bias"))
        t = F.linear(t, w, b)
        if layer != "proj_out":
            t = F.silu(t)
    return t.reshape(2560, 6)


def reference_velocity(f, emb, hidden, frames, ph, pw):
    def weight(key):
        return f.get_tensor(key).bfloat16()

    mean = hidden.square().mean(-1, keepdim=True)
    rms = (mean + 1e-5).sqrt()
    x = hidden / rms
    x = x * weight("vid_out_norm.weight")
    x = x * (emb[:, 1] + weight("vid_out_ada.out_scale")) + (emb[:, 0] + weight("vid_out_ada.out_shift"))
    patches = F.linear(x, weight("vid_out.proj.weight"), weight("vid_out.proj.bias"))
    # NaPatchOut preserves T while unpacking (dy, dx, c) within each spatial patch.
    return patches.reshape(frames, ph, pw, 2, 2, 16).permute(0, 1, 3, 2, 4, 5).reshape(frames, ph * 2, pw * 2, 16)


def check(source, time_source, decoder, host, model, plugin_home, fixture):
    ph, pw = 2, 3
    with Image.open(Path(__file__).resolve().parents[2] / "tests/data/media/quad.png") as image:
        (fixture / "input.rgb").write_bytes(image.convert("RGB").resize((pw * 16, ph * 16)).tobytes())
    gen = torch.Generator().manual_seed(519)
    hidden = torch.randn(ph * pw, 2560, dtype=torch.bfloat16, generator=gen)
    hidden[0] *= 0.002  # Exercise eps in the RMS denominator.
    noise = torch.randn(1, 2 * ph, 2 * pw, 16, dtype=torch.bfloat16, generator=gen)
    for name, tensor in (("post-transformer", hidden), ("shared-noise", noise)):
        (fixture / f"{name}.bf16").write_bytes(tensor.view(torch.uint16).numpy().tobytes())
    subprocess.run([host, model, plugin_home, fixture, "--visual-head"], check=True)

    def read(name, shape):
        data = bytearray((fixture / f"{name}.bf16").read_bytes())
        return torch.frombuffer(data, dtype=torch.bfloat16).reshape(shape)

    with safe_open(time_source, framework="pt", device="cpu") as time:
        emb = reference_embedding(time)
    with safe_open(source, framework="pt", device="cpu") as f:
        expected = reference_velocity(f, emb, hidden, 1, ph, pw)
        mean = hidden.square().mean(-1, keepdim=True)
        assert ((mean + 1e-5).sqrt() != (mean.float() + 1e-5).bfloat16().sqrt()).any()
    velocity = read("velocity", noise.shape)
    torch.testing.assert_close(velocity, expected, rtol=0, atol=0)
    endpoint = read("endpoint", noise.shape)
    torch.testing.assert_close(endpoint, noise - velocity, rtol=0, atol=0)
    print(f"All {expected.numel()} BF16 THWC velocity elements and one-step endpoint elements match exactly")
    with safe_open(decoder, framework="pt", device="cpu") as f:
        expected_rgb = decode(f, noise - expected)
    raw = read("decoded", expected_rgb.shape)
    compare("visual head through one-step endpoint and decoder", raw, expected_rgb, 0.015)
    data = bytearray((fixture / "decoded.rgb").read_bytes())
    torch.testing.assert_close(torch.frombuffer(data, dtype=torch.uint8).reshape(raw.shape), rgb8(raw), rtol=0, atol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "time_source", "decoder", "host", "model"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("plugin_home")
    parser.add_argument("fixture", type=Path)
    check(**vars(parser.parse_args()))
