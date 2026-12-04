"""Check the distilled 3B default still sampler with an independent test velocity."""
import argparse
import subprocess
from pathlib import Path

import torch
from PIL import Image
from safetensors import safe_open

from prototype.seedvr2.check_vae_encoder import compare
from prototype.seedvr2.check_vae_roundtrip import decode, rgb8


def check(projection, decoder, host, model, plugin_home, fixture):
    with Image.open(Path(__file__).resolve().parents[2] / "tests/data/media/quad.png") as image:
        (fixture / "input.rgb").write_bytes(image.convert("RGB").crop((0, 0, 32, 16)).tobytes())

    shape = (1, 2, 4, 16)
    generator = torch.Generator().manual_seed(384)
    shared = torch.randn(shape, dtype=torch.bfloat16, generator=generator)
    velocity = torch.randn(shape, dtype=torch.bfloat16, generator=generator)
    for name, tensor in (("shared-noise", shared), ("velocity", velocity)):
        (fixture / f"{name}.bf16").write_bytes(tensor.view(torch.uint16).numpy().tobytes())
    subprocess.run([host, model, plugin_home, fixture, "--sampler"], check=True)

    def read(name, dims):
        data = bytearray((fixture / f"{name}.bf16").read_bytes())
        return torch.frombuffer(data, dtype=torch.bfloat16).view(dims)

    # UniformTrailing(steps=1), backward Euler get_endpoint, and LERP.convert_from_pred(v_lerp).
    t = torch.arange(1., 0., -1.).to(torch.bfloat16) * 1000.
    b = t / 1000.
    a = 1. - b
    native_noise = read("native-noise", shape)
    assert not torch.equal(native_noise, shared)
    for x_t, key in ((shared, "endpoint"), (native_noise, "native-latent")):
        endpoint = (x_t - b * velocity) / (a + b)
        torch.testing.assert_close(read(key, shape), endpoint, rtol=0, atol=0)
    rounded = (shared.float() - velocity.float() != read("endpoint", shape).float()).sum().item()
    assert rounded > 0
    print(f"BF16 endpoint rounding changes {rounded}/{shared.numel()} unrounded FP32 differences")
    encoded = read("encoded", shape)
    with safe_open(projection, framework="pt", device="cpu") as source:
        w = source.get_tensor("vid_in.proj.weight").float()
        bias = source.get_tensor("vid_in.proj.bias").float()
        for noise, key in ((shared, "projected"), (native_noise, "native-projected")):
            condition = torch.cat([noise, encoded, torch.ones_like(encoded[..., :1])], dim=-1)
            patches = condition.reshape(1, 2, 2, 2, 33).permute(0, 2, 1, 3, 4).reshape(2, 132)
            expected = torch.nn.functional.linear(patches.float(), w, bias).bfloat16()
            compare(key + " noise + encoded LQ + mask", read(key, (2, 2560)), expected, 0.001)
    with safe_open(decoder, framework="pt", device="cpu") as source:
        expected = decode(source, read("endpoint", shape))
    actual = read("decoded", expected.shape)
    compare("fixture velocity endpoint through native decoder", actual, expected, 0.015)
    data = bytearray((fixture / "decoded.rgb").read_bytes())
    torch.testing.assert_close(torch.frombuffer(data, dtype=torch.uint8).reshape(actual.shape), rgb8(actual), atol=0, rtol=0)
    print("T=1000, 128/128 BF16 endpoints exact for shared and native noise, repeated native seed exact, high-word change distinct")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("projection", "decoder", "host", "model"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("plugin_home")
    parser.add_argument("fixture", type=Path)
    check(**vars(parser.parse_args()))
