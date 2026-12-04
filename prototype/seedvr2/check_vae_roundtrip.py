"""Check a host-only encoder→posterior mode→decoder fixture with no denoiser."""
import argparse
import subprocess
from pathlib import Path

import torch
from PIL import Image
from safetensors import safe_open

from prototype.seedvr2.check_vae_decoder import upsample
from prototype.seedvr2.check_vae_encoder import (
    attention,
    compare,
    norm_silu,
    reference_latent,
    residual,
)
from prototype.seedvr2.check_vae_stem import causal_conv, rounded_params


def decode(file, scaled):
    dtype = scaled.dtype
    frame = (scaled[0].float() / 0.9152).to(dtype).permute(2, 0, 1)

    def conv(x, name):
        return causal_conv(x[:, None], *rounded_params(file, name, dtype))[:, 0].to(dtype)

    frame = conv(frame, "decoder.conv_in")
    frame = residual(file, "decoder.mid_block.resnets.0", frame)
    frame = attention(file, frame, "decoder.mid_block.attentions.0")
    frame = residual(file, "decoder.mid_block.resnets.1", frame)
    for i in range(4):
        for j in range(3):
            frame = residual(file, f"decoder.up_blocks.{i}.resnets.{j}", frame)
        if i < 3:
            frame = upsample(file, f"decoder.up_blocks.{i}.upsamplers.0", frame, 2 if i < 2 else 1)
    return conv(norm_silu(file, "decoder.conv_norm_out", frame), "decoder.conv_out").permute(1, 2, 0)


def rgb8(decoded):
    # The pinned BF16 path clamps, halves and adds 0.5 in the sample dtype.
    return (decoded.clamp(-1, 1).mul(0.5).add(0.5).float() * 255).round().byte()


def check(encoder, decoder, host, model, plugin_home, fixture):
    source = Path(__file__).resolve().parents[2] / "tests/data/media/quad.png"
    # An odd-sized crop exercises bottom/right black padding and final cropping at the pixel boundary.
    with Image.open(source) as image:
        original = image.convert("RGB").crop((2, 2, 31, 15))
    padded = Image.new("RGB", (32, 16))
    padded.paste(original)
    pixels = padded.tobytes()
    (fixture / "input.rgb").write_bytes(pixels)
    subprocess.run([host, model, plugin_home, fixture], check=True)

    def read(name, dtype, shape):
        return torch.frombuffer(bytearray((fixture / name).read_bytes()), dtype=dtype).reshape(shape)

    scaled = read("encoded.bf16", torch.bfloat16, (1, 2, 4, 16))
    raw = read("decoded.bf16", torch.bfloat16, (16, 32, 3))
    rgb = read("decoded.rgb", torch.uint8, raw.shape)
    torch.testing.assert_close(rgb, rgb8(raw), rtol=0, atol=0)
    fp32_restore = rgb8(raw.float())
    changed = (rgb != fp32_restore).sum().item()
    assert changed > 0
    print(f"All {rgb.numel()} RGB8 channels match BF16 restore, FP32 restore changes {changed}")
    normalised = (torch.frombuffer(bytearray(pixels), dtype=torch.uint8).view(16, 32, 3).permute(2, 0, 1)
                  .float().div(255) - 0.5) / 0.5
    width, height = original.size
    actual = rgb[:height, :width]
    Image.frombytes("RGB", original.size, actual.contiguous().numpy().tobytes()).save(fixture / "reconstructed.png")
    with safe_open(encoder, framework="pt", device="cpu") as enc, safe_open(decoder, framework="pt", device="cpu") as dec:
        for dtype in (torch.bfloat16, torch.float16):
            latent = reference_latent(enc, normalised, dtype)
            compare(f"{dtype} scaled mode", scaled, latent, 0.01)
            expected = decode(dec, latent)
            compare(f"{dtype} decoder RGB", raw, expected, 0.012)
            target = rgb8(expected)[:height, :width]
            diff = (actual.float() - target.float()).abs()
            print(f"{dtype} cropped RGB8 {width}x{height} MAE {diff.mean():.4f}, max {diff.max():.0f}")
            assert diff.mean() < 0.75 and diff.max() <= 8


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("encoder", "decoder", "host", "model"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("plugin_home")
    parser.add_argument("fixture", type=Path)
    check(**vars(parser.parse_args()))
