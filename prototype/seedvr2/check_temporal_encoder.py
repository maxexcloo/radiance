"""Check an indivisible s8/t4 RGB clip through the scaled mode and a sampler-bypassed VAE round trip."""
import argparse
import subprocess
from pathlib import Path

import torch
from safetensors import safe_open

from prototype.seedvr2.check_temporal_decoder import reference as decode
from prototype.seedvr2.check_vae_encoder import compare, reference_latent
from prototype.seedvr2.check_vae_roundtrip import rgb8


def check(encoder, decoder, host, model, home, fixture):
    t, y, x, c = torch.meshgrid(torch.arange(9), torch.arange(16), torch.arange(16), torch.arange(3), indexing="ij")
    source = (47 * t + 11 * y + 7 * x + 53 * c + (t % 3) * y * x).byte()
    (fixture / "source.rgb").write_bytes(source.numpy().tobytes())
    subprocess.run([host, model, home, fixture, "--temporal-vae"], check=True)

    def read(file, dtype, shape):
        return torch.frombuffer(bytearray((fixture / file).read_bytes()), dtype=dtype).reshape(shape)

    actual = read("encoded-9.bf16", torch.bfloat16, (3, 2, 2, 16))
    for frames in (1, 5):
        length = (frames - 1) // 4 + 1
        prefix = read(f"encoded-{frames}.bf16", torch.bfloat16, (length, 2, 2, 16))
        assert torch.equal(actual[:length], prefix)
        print(f"{frames} fresh RGB frames: all {prefix.numel()} scaled latent values match the longer prefix")
    restored = read("bypass.rgb", torch.uint8, source.shape)
    normalised = (source.permute(3, 0, 1, 2).float() / 255.0 - 0.5) / 0.5
    with safe_open(encoder, framework="pt", device="cpu") as enc, safe_open(decoder, framework="pt", device="cpu") as dec:
        for dtype in (torch.bfloat16, torch.float16):
            expected = reference_latent(enc, normalised, dtype)
            compare(f"{dtype} 9→3 causal encoder scaled posterior mode", actual, expected, 0.01)
            _, rgb = decode(dec, expected, dtype)
            diff = (rgb8(rgb).float() - restored.float()).abs()
            print(f"{dtype} 9-frame VAE round trip, sampler bypass: RGB8 MAE {diff.mean():.6g}, max {diff.max():.0f}")
            assert diff.mean() < 1 and diff.max() < 0.05 * 255
        # Feeding the same scaled mode isolates decoder error from encoder rounding.
        _, rgb = decode(dec, actual, torch.bfloat16)
        diff = (rgb8(rgb).float() - restored.float()).abs()
        print(f"Shared native latent, BF16 decoder reference: RGB8 MAE {diff.mean():.6g}, max {diff.max():.0f}")
        assert diff.mean() < 0.8 and diff.max() <= 9


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", type=Path)
    parser.add_argument("decoder", type=Path)
    parser.add_argument("host", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("home")
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    check(args.encoder, args.decoder, args.host, args.model, args.home, args.fixture)
