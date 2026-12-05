"""Check the seven-frame packaged CPU run against independent trained BF16 operations."""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from prototype.seedvr2.check_full_still import errors, read_bf16
from prototype.seedvr2.check_nadit_blocks import reference_block
from prototype.seedvr2.check_temporal_decoder import reference as decode
from prototype.seedvr2.check_temporal_windows import reference
from prototype.seedvr2.check_vae_encoder import reference_latent
from prototype.seedvr2.check_vae_roundtrip import rgb8
from prototype.seedvr2.check_video_blocks import geometry, pinned_attention, project
from prototype.seedvr2.check_visual_head import reference_embedding, reference_velocity
from prototype.seedvr2.prepare_block0_input import fixed_positive


def check(directory, source, positive, encoder, decoder, upstream):
    grid = (3, 1, 2)
    shape = (3, 2, 4, 16)
    noise = read_bf16(directory / "shared-noise.bf16", shape)
    velocity = read_bf16(directory / "velocity.bf16", shape)
    endpoint = read_bf16(directory / "endpoint.bf16", shape)
    assert torch.equal(endpoint, noise - velocity)
    pixels = torch.frombuffer(bytearray((directory / "source.rgb").read_bytes()), dtype=torch.uint8).view(7, 16, 32, 3)
    padded = pixels[[0, 1, 2, 3, 4, 5, 6, 5, 4]].permute(3, 0, 1, 2)
    with safe_open(encoder, framework="pt") as f:
        mode = reference_latent(f, (padded.float() / 255 - 0.5) / 0.5, torch.bfloat16)
    with safe_open(source, framework="pt") as f:
        emb = reference_embedding(f)
        streams = {"vid": project(f, noise, mode),
                   "txt": torch.nn.functional.linear(fixed_positive(positive), f.get_tensor("txt_in.weight").bfloat16(),
                                                     f.get_tensor("txt_in.bias").bfloat16())}
        native_hidden = read_bf16(directory / "native-vid.bf16", (6, 2560))
        assert torch.equal(reference_velocity(f, emb, native_hidden, *grid), velocity)
    ref = reference(upstream)
    layouts = [geometry(ref, grid, shift) for shift in (False, True)]
    sdpa = pinned_attention(upstream)
    for i in range(32):
        with safe_open(source, framework="pt") as f:
            keys = f.keys()
            weights = {key: f.get_tensor(key) for key in keys if key.startswith(f"blocks.{i}.")}
        streams = reference_block(weights, i, streams, emb.flatten(), layouts[i % 2], None, False,
                                  varlen_attention=sdpa)
        del weights
    with safe_open(source, framework="pt") as f:
        expected_velocity = reference_velocity(f, emb, streams["vid"], *grid)
    with safe_open(decoder, framework="pt") as f:
        _, decoded = decode(f, noise - expected_velocity, torch.bfloat16)
    expected = rgb8(decoded)[:7]
    actual = torch.frombuffer(bytearray((directory / "trim.rgb").read_bytes()), dtype=torch.uint8).reshape_as(expected)
    assert torch.equal(actual, rgb8(read_bf16(directory / "decoded.bf16", (9, 16, 32, 3)))[:7])
    delta = (actual.float() - expected.float()).abs().flatten(1)
    nearest = (actual.float()[:, None] - expected.float()[None]).abs().flatten(2).mean(2).argmin(1)
    assert torch.equal(nearest, torch.arange(7))
    print(json.dumps({"frames": len(actual), "velocity": errors(velocity, expected_velocity),
                      "mae": float(delta.mean()), "max": int(delta.max()), "frame_mae": delta.mean(1).tolist(),
                      "frame_max": delta.amax(1).int().tolist(), "nearest": nearest.tolist()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "source", "positive", "encoder", "decoder", "upstream"):
        parser.add_argument(name, type=Path)
    with torch.inference_mode():
        check(**vars(parser.parse_args()))
