"""Package the converted one-step SeedVR2 transformer and both VAE halves for restoration."""
import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def bundle(convert, home, model, encoder, decoder, output, tile_side, seed, fixture_one_block, plan_only):
    index = json.loads((model / "model.safetensors.index.json").read_text())
    if index["metadata"]["timestep"] != 1000 or tile_side < 16 or tile_side % 16 or tile_side > 4096:
        raise ValueError("expected a one-step model and a 16-aligned tile side within 4096 pixels")
    if not 0 <= seed < 2**64:
        raise ValueError("the package seed must fit an unsigned 64-bit word")
    # Radiance stores integer metadata as signed 64-bit values.
    signed_seed = seed if seed < 2**63 else seed - 2**64
    blocks = 1 if fixture_one_block else 32
    arch = "seedvr2_one_block_fixture" if fixture_one_block else "seedvr2_3b_still"
    weights = index["weight_map"]
    shards = {weights[key] for key in ("dit.positive_hidden", "dit.input_projection.weight", "dit.vid_out.weight")}
    shards.update(weights[f"dit.block{i}.rotary_coefficients"] for i in range(blocks))
    with TemporaryDirectory() as directory:
        config = {"model_type": arch, "num_hidden_layers": blocks, "hidden_size": 2560,
                  "num_attention_heads": 20, "intermediate_size": 6912, "vocab_size": 1}
        (Path(directory) / "config.json").write_text(json.dumps(config))
        args = [convert, encoder, "--add", decoder, "--config", directory]
        for name in sorted(shards):
            args.extend(["--add", model / name])
        args.extend(["--arch", arch, "--home", home, "--kernels", "ref", "--set", "radiance.text=none",
                     "--set", f"seedvr2.tile_side={tile_side}", "--set", f"seedvr2.seed={signed_seed}",
                     "--max-tok", str((tile_side // 16)**2), "-o", output])
        if plan_only:
            args.append("--plan-only")
        subprocess.run(args, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("convert", "home", "model", "encoder", "decoder", "output"):
        p.add_argument(key, type=str if key == "home" else Path)
    p.add_argument("--tile-side", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fixture-one-block", action="store_true")
    p.add_argument("--plan-only", action="store_true")
    bundle(**vars(p.parse_args()))
