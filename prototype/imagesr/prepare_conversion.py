"""Stage a textless checkpoint and bake the ImageSR output modulation row."""
import argparse
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from diffusers.models.transformers.transformer_kandinsky import Kandinsky5Modulation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("weights", type=Path)
parser.add_argument("stage", type=Path)
parser.add_argument("--layers", choices=[1, 50], type=int, default=50)
args = parser.parse_args()
args.stage.mkdir()
(args.stage / "vae").symlink_to((args.weights / "vae").resolve(), target_is_directory=True)

def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


write_json(args.stage / "model_index.json", {"_class_name": "KandinskyImageSRPipeline"})
write_json(args.stage / "radiance.json", {"text": "none"})
component = args.stage / "transformer"
component.mkdir()
config = json.loads((args.weights / "transformer/config.json").read_text())
config["num_visual_blocks"] = args.layers
pipeline = json.loads((args.weights / "model_index.json").read_text())
scales = {}
for factor in (1, 2, 4):
    timestep = float(pipeline["one_step_t_by_factor"][str(factor)])
    row = config["baked_timesteps"].index(timestep)
    scales[factor] = row
    config[f"imagesr_timestep_x{factor}"] = timestep
    config[f"imagesr_timestep_row_x{factor}"] = row
write_json(component / "config.json", config)
# v2.4.1 reads typed dimensions from this component in a Diffusers import.
# The textless tokenizer has one control token, and the component owns no weights.
geometry = args.stage / "language_model"
geometry.mkdir()
write_json(geometry / "config.json", {
    "num_hidden_layers": args.layers,
    "hidden_size": config["model_dim"],
    "num_attention_heads": config["model_dim"] // sum(config["axes_dims"]),
    "head_dim": sum(config["axes_dims"]),
    "intermediate_size": config["ff_dim"],
    "vocab_size": 1,
})
save_file({}, geometry / "model.safetensors")
base = "diffusion_pytorch_model.safetensors"
shard = args.weights / "transformer" / base
with safe_open(shard, framework="pt") as file:
    if args.layers == 50:
        os.link(shard, component / base)
        keys = file.keys()
    else:
        keys = [name for name in file.keys()
                if not name.startswith("visual_transformer_blocks.") or
                name.startswith("visual_transformer_blocks.0.")]
        save_file({name: file.get_tensor(name) for name in keys}, component / base)
    modulation = Kandinsky5Modulation(config["time_dim"], config["model_dim"], 2)
    modulation.load_state_dict({
        name: file.get_tensor(f"out_layer.modulation.{name}")
        for name in modulation.state_dict()
    }, assign=True)
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        time_embeddings = file.get_tensor("time_embed_table")
        output_modulation = {
            f"imagesr_output_mod_x{factor}": modulation(time_embeddings[row:row + 1]).contiguous()
            for factor, row in scales.items()
        }

derived = "imagesr_output_mod.safetensors"
save_file(output_modulation, component / derived)
index = {name: base for name in keys}
index.update(dict.fromkeys(output_modulation, derived))
write_json(component / "diffusion_pytorch_model.safetensors.index.json", {"weight_map": index})
