"""Compare the first real checkpoint block at reduced spatial geometry."""
import argparse
from pathlib import Path

import torch
from diffusers import AutoencoderKL
from safetensors import safe_open
from safetensors.torch import save_file

from kandinsky_image_sr.baked_transformer import KandinskyImageSRBakedTransformer3DModel

from record_reference import source

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("transformer", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--vae", type=Path)
args = parser.parse_args()
torch.set_num_threads(1)
model = KandinskyImageSRBakedTransformer3DModel(
    num_visual_blocks=1, axes_dims=(32, 48, 48), baked_latent_size=8, baked_visual_modulation=True,
    baked_timesteps=(0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05),
)
state = {}
with safe_open(args.transformer, framework="pt") as file:
    for name, value in model.state_dict().items():
        item = file.get_tensor(name)
        state[name] = item[: value.shape[0]] if name.endswith("_table") else item
model.load_state_dict(state, assign=True)
pixels = source(64, 64).float().div(255)
mode = (torch.arange(1024).reshape(1, 16, 8, 8) % 127 / 31 - 2).bfloat16()
if args.vae:
    vae = AutoencoderKL.from_pretrained(args.vae, dtype=torch.bfloat16, local_files_only=True)
    with torch.inference_mode():
        mode = vae.encode((2 * pixels[None] - 1).bfloat16()).latent_dist.mode()
lq = mode.float() * 0.3611
with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
    output_mod = model.out_layer.modulation(model.time_embed_table[6:7])
    prediction = model(
        lq.permute(0, 2, 3, 1).unsqueeze(1).bfloat16(), None, torch.tensor([50.0]), None,
        (torch.arange(1), torch.arange(4), torch.arange(4)), None, return_dict=False,
    )
    corrected = ((lq - 0.05 * prediction[:, 0].permute(0, 3, 1, 2).float()) / 0.3611).bfloat16()

tensors = {
    "input": (2 * pixels[None] - 1).bfloat16(), "mode": mode.contiguous(),
    "prediction": prediction.contiguous(), "decoder_input": corrected.contiguous(),
    "output_mod": output_mod.contiguous(),
}
if args.vae:
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        decoded = vae.decode(corrected).sample.float().clamp(-1, 1)
    tensors["output"] = ((decoded + 1) * 0.5).contiguous()
save_file(tensors, args.output)
