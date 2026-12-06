#!/usr/bin/env python3
"""Stage Kandinsky ImageSR for rad-convert with data/recipes/kandinsky-imagesr-bf16.recipe.

The staged checkpoint is textless. For each scale (1, 2, 4) it records the pipeline's one-step
timestep and that timestep's row in the baked table, and bakes the output modulation row, so the
plugin runs no time embedding. Weights are hard-linked, not copied. Needs Diffusers 0.41.
"""

import argparse
import json
import os
from pathlib import Path

import torch
from diffusers.models.transformers.transformer_kandinsky import Kandinsky5Modulation
from safetensors import safe_open
from safetensors.torch import save_file


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, help="the Kandinsky ImageSR checkpoint directory")
    parser.add_argument("stage", type=Path, help="new directory to pass to rad-convert")
    args = parser.parse_args()
    args.stage.mkdir()
    (args.stage / "vae").symlink_to((args.weights / "vae").resolve(), target_is_directory=True)
    write_json(args.stage / "model_index.json", {"_class_name": "KandinskyImageSRPipeline"})
    write_json(args.stage / "radiance.json", {"text": "none"})

    component = args.stage / "transformer"
    component.mkdir()
    config = json.loads((args.weights / "transformer/config.json").read_text())
    config["num_visual_blocks"] = 50
    pipeline = json.loads((args.weights / "model_index.json").read_text())
    rows = {}
    for factor in (1, 2, 4):
        timestep = float(pipeline["one_step_t_by_factor"][str(factor)])
        rows[factor] = config["baked_timesteps"].index(timestep)
        config[f"imagesr_timestep_x{factor}"] = timestep
        config[f"imagesr_timestep_row_x{factor}"] = rows[factor]
    write_json(component / "config.json", config)

    # rad-convert reads the transformer's typed dimensions from a language-model component. The
    # textless tokenizer has one control token, and the component owns no weights.
    geometry = args.stage / "language_model"
    geometry.mkdir()
    write_json(geometry / "config.json", {
        "num_hidden_layers": config["num_visual_blocks"],
        "hidden_size": config["model_dim"],
        "num_attention_heads": config["model_dim"] // sum(config["axes_dims"]),
        "head_dim": sum(config["axes_dims"]),
        "intermediate_size": config["ff_dim"],
        "vocab_size": 1,
    })
    save_file({}, geometry / "model.safetensors")

    base = "diffusion_pytorch_model.safetensors"
    shard = args.weights / "transformer" / base
    os.link(shard, component / base)
    with safe_open(shard, framework="pt") as file:
        keys = list(file.keys())
        modulation = Kandinsky5Modulation(config["time_dim"], config["model_dim"], 2)
        modulation.load_state_dict({name: file.get_tensor(f"out_layer.modulation.{name}")
                                    for name in modulation.state_dict()}, assign=True)
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
            table = file.get_tensor("time_embed_table")
            derived = {f"imagesr_output_mod_x{factor}": modulation(table[row:row + 1]).contiguous()
                       for factor, row in rows.items()}
    name = "imagesr_output_mod.safetensors"
    save_file(derived, component / name)
    index = dict.fromkeys(keys, base) | dict.fromkeys(derived, name)
    write_json(component / f"{base}.index.json", {"weight_map": index})


if __name__ == "__main__":
    main()
