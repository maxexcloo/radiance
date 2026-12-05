"""Check the fresh temporal conditioning/one-step adapter using supplied post-transformer hidden states."""
import argparse
import subprocess
from pathlib import Path

import torch
from safetensors import safe_open

from prototype.seedvr2.check_temporal_decoder import reference as decode
from prototype.seedvr2.check_vae_encoder import compare, reference_latent
from prototype.seedvr2.check_vae_roundtrip import rgb8
from prototype.seedvr2.check_visual_head import reference_embedding, reference_velocity


def check(encoder, decoder, projection, head, time_source, host, model, home, fixture):
    t, y, x, c = torch.meshgrid(torch.arange(7), torch.arange(16), torch.arange(32), torch.arange(3), indexing="ij")
    source = (47 * t + 11 * y + 7 * x + 53 * c + (t % 3) * y * x).byte()
    (fixture / "source.rgb").write_bytes(source.numpy().tobytes())
    gen = torch.Generator().manual_seed(519)
    hidden = torch.randn(6, 2560, dtype=torch.bfloat16, generator=gen)
    hidden[0] *= 0.002
    shared = torch.randn(3, 2, 4, 16, dtype=torch.bfloat16, generator=gen)
    for name, tensor in (("post-transformer", hidden), ("shared-noise", shared)):
        (fixture / f"{name}.bf16").write_bytes(tensor.view(torch.uint16).numpy().tobytes())
    subprocess.run([host, model, home, fixture, "--temporal-sampler"], check=True)

    def read(name, shape, dtype=torch.bfloat16):
        return torch.frombuffer(bytearray((fixture / name).read_bytes()), dtype=dtype).reshape(shape)

    padded = source[[0, 1, 2, 3, 4, 5, 6, 5, 4]]
    for n, expected in ((7, padded), (2, source[[0, 1, 1, 1, 1]])):
        assert torch.equal(read(f"pad-{n}.f32", expected.shape, torch.float32), expected.float())
    encoded = read("encoded-7.bf16", shared.shape)
    for frames in (1, 5):
        length = (frames - 1) // 4 + 1
        assert torch.equal(encoded[:length], read(f"encoded-{frames}.bf16", (length, 2, 4, 16)))
    with safe_open(encoder, framework="pt", device="cpu") as f:
        expected = reference_latent(f, (padded.permute(3, 0, 1, 2).float() / 255 - 0.5) / 0.5, torch.bfloat16)
        compare("Reflected input to scaled 3-frame latent", encoded, expected, 0.01)

    with safe_open(time_source, framework="pt", device="cpu") as f:
        emb = reference_embedding(f)
    with safe_open(head, framework="pt", device="cpu") as f:
        velocity = reference_velocity(f, emb, hidden, 3, 1, 2)
    assert torch.equal(velocity, read("velocity.bf16", shared.shape))
    native = read("native-noise.bf16", shared.shape)
    assert not torch.equal(native, shared)
    with safe_open(projection, framework="pt", device="cpu") as f:
        w, b = (f.get_tensor("vid_in.proj." + k).float() for k in ("weight", "bias"))
        for noise, prefix in ((shared, ""), (native, "native-")):
            condition = torch.cat((noise, encoded, torch.ones_like(encoded[..., :1])), -1)
            patches = condition.reshape(3, 1, 2, 2, 2, 33).permute(0, 1, 3, 2, 4, 5).reshape(6, 132)
            expected = torch.nn.functional.linear(patches.float(), w, b).bfloat16()
            compare(prefix + "projected clip", read(prefix + "projected.bf16", expected.shape), expected, 0.001)
            assert torch.equal(read(prefix + "endpoint.bf16", shared.shape), noise - velocity)
    print("384 BF16 THWC velocities and both 384-element endpoints exact with supplied post-transformer states")
    raw = read("decoded.bf16", (9, 16, 32, 3))
    restored = read("trim.rgb", source.shape, torch.uint8)
    assert torch.equal(restored, rgb8(raw)[:len(source)])
    with safe_open(decoder, framework="pt", device="cpu") as f:
        _, expected = decode(f, shared - velocity, torch.bfloat16)
    compare("Nine decoded frames with injected hidden states", raw, expected, 0.015)
    error = (restored.float() - rgb8(expected)[:len(source)].float()).abs()
    print(f"Trimmed 7-frame RGB8 vs BF16 reference: MAE {error.mean():.6g}, max {error.max():.0f}")
    assert error.mean() < 1 and error.max() < 0.05 * 255


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("encoder", "decoder", "projection", "head", "time_source", "host", "model"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("home")
    parser.add_argument("fixture", type=Path)
    check(**vars(parser.parse_args()))
