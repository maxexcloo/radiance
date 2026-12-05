"""Compare the seven native RGB frames to the independent RGB→VAE→NaDiT→head→VAE trajectory."""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from prototype.seedvr2.check_full_still import errors, read_bf16
from prototype.seedvr2.check_temporal_decoder import reference as decode
from prototype.seedvr2.check_vae_roundtrip import rgb8
from prototype.seedvr2.check_visual_head import reference_embedding, reference_velocity


def check(source, decoder, forward, host):
    shape = (3, 2, 4, 16)
    noise = read_bf16(host / "shared-noise.bf16", shape)
    velocity = read_bf16(host / "velocity.bf16", shape)
    endpoint = read_bf16(host / "endpoint.bf16", shape)
    assert torch.equal(endpoint, noise - velocity)
    restored = torch.frombuffer(bytearray((host / "trim.rgb").read_bytes()), dtype=torch.uint8).reshape(7, 16, 32, 3)
    raw = read_bf16(host / "decoded.bf16", (9, 16, 32, 3))
    assert torch.equal(restored, rgb8(raw)[:7])
    for branch in ("vid", "txt"):
        name = f"native-{branch}.bf16"
        assert (host / name).read_bytes() == (forward / name).read_bytes()
    with safe_open(source, framework="pt") as f:
        emb = reference_embedding(f)
        native_hidden = read_bf16(host / "native-vid.bf16", (6, 2560))
        expected_local = reference_velocity(f, emb, native_hidden, 3, 1, 2)
        torch.testing.assert_close(expected_local, velocity, rtol=0, atol=0)
        continuous_hidden = read_bf16(forward / "reference-vid.bf16", (6, 2560))
        continuous_velocity = reference_velocity(f, emb, continuous_hidden, 3, 1, 2)
    with safe_open(decoder, framework="pt") as f:
        _, expected = decode(f, noise - continuous_velocity, torch.bfloat16)
    expected_rgb = rgb8(expected)[:7]
    delta = (restored.float() - expected_rgb.float()).abs().flatten(1)
    # Each native frame must be closest to its corresponding independent reference frame.
    distances = (restored.float()[:, None] - expected_rgb.float()[None]).abs().flatten(2).mean(2)
    assert torch.equal(distances.argmin(1), torch.arange(7))
    report = {
        "native_frames": len(restored),
        "native_head_exact": int((velocity == expected_local).sum()),
        "endpoint_exact": int((endpoint == noise - velocity).sum()),
        "continuous_velocity": errors(velocity, continuous_velocity),
        "continuous_endpoint": errors(endpoint, noise - continuous_velocity),
        "continuous_rgb8_mae": float(delta.mean()),
        "continuous_rgb8_max": int(delta.max()),
        "per_frame_mae": delta.mean(1).tolist(),
        "per_frame_max": delta.amax(1).int().tolist(),
        "nearest_reference_frame": distances.argmin(1).tolist(),
    }
    print(json.dumps(report, indent=2))
    (host / "reference.rgb").write_bytes(expected_rgb.contiguous().numpy().tobytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "decoder", "forward", "host"):
        p.add_argument(arg, type=Path)
    with torch.inference_mode():
        check(**vars(p.parse_args()))
