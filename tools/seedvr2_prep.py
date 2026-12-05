#!/usr/bin/env python3
"""Convert SeedVR2 3B into a one-step restoration package for arch/seedvr2_3b_still.

Inputs are pinned: numz/SeedVR2_comfyUI revision 09ced710 (`seedvr2_ema_3b_fp8_e4m3fn.safetensors`
and `ema_vae_fp16.safetensors`) and the fixed positive prompt embedding `pos_emb.pt`. The
transformer is baked at the single step t=1000: the timestep embedding is folded into every
AdaSingle shift, scale and gate, and the positive prompt is projected through `txt_in` once.
The staged shards are then packaged with rad-convert.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from io import BytesIO
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

MODEL_SHA256 = "3bf1e43ebedd570e7e7a0b1b60d6a02e105978f505c8128a241cde99a8240cff"
VAE_SHA256 = "20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1"
POSITIVE_SHA256 = "fa07a14844314772266b66c3b95deb0027696d8fe7065721263db5176f45d799"
# configs_3b/main.yaml scales the deterministic posterior mode with this scalar.
SCALING_FACTOR = 0.9152
WIDTH, FF, BLOCKS, TEXT_ROWS = 2560, 6912, 32, 58


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def streams(index: int):
    # Ten multimodal blocks, then 22 whose video and text streams share parameters.
    return ("vid", "txt") if index < 10 else ("all",)


# ---------------------------------------------------------------- transformer (E4M3FN -> BF16)

def weight(ckpt, name, shape):
    tensor = ckpt.get_tensor(name)
    if tensor.dtype != torch.float8_e4m3fn or tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"expected E4M3FN {name} with shape {shape}")
    return tensor.bfloat16()


def linear(ckpt, x, name, width):
    return F.linear(x, weight(ckpt, name + ".weight", (width, x.shape[-1])),
                    weight(ckpt, name + ".bias", (width,)))


def timestep(ckpt):
    # Uniform trailing at one step gives t=1000; the upstream embedding is [sin, cos].
    phase = 1000 * torch.exp(-math.log(10000) * torch.arange(128, dtype=torch.float32) / 128)
    time = torch.cat((phase.sin(), phase.cos())).bfloat16()[None]
    time = F.silu(linear(ckpt, time, "emb_in.proj_in", WIDTH))
    time = F.silu(linear(ckpt, time, "emb_in.proj_hid", WIDTH))
    # [channel, attention/mlp, shift/scale/gate]
    return linear(ckpt, time, "emb_in.proj_out", WIDTH * 6).reshape(WIDTH, 2, 3)


def block(ckpt, time, i):
    out = {}
    attn, mlp = time[:, 0], time[:, 1]
    # rotary-embedding-torch 0.5.3 rounds the product in the ladder dtype, then casts to float.
    freqs = weight(ckpt, f"blocks.{i}.attn.rope.rope.freqs", (21,))
    angles = (torch.arange(128).bfloat16()[:, None] * freqs).float()
    out[f"dit.block{i}.rotary_coefficients"] = torch.cat((angles.cos(), angles.sin()), dim=1)
    for s in streams(i):
        p, src = f"dit.block{i}.{s}", f"blocks.{i}"
        for k, mode in enumerate(("shift", "scale")):
            v = attn[:, k] + weight(ckpt, f"{src}.ada.{s}.attn_{mode}", (WIDTH,))
            out[f"{p}.{mode}"] = v[None] if mode == "shift" else v
        out[f"{p}.qkv.weight"] = weight(ckpt, f"{src}.attn.proj_qkv.{s}.weight", (3 * WIDTH, WIDTH))
        out[f"{p}.qk_gain"] = torch.cat([weight(ckpt, f"{src}.attn.norm_{q}.{s}.weight", (128,)).repeat(20)
                                         for q in ("q", "k")])
        out[f"{p}.out.weight"] = weight(ckpt, f"{src}.attn.proj_out.{s}.weight", (WIDTH, WIDTH))
        out[f"{p}.out.bias"] = weight(ckpt, f"{src}.attn.proj_out.{s}.bias", (WIDTH,))
        out[f"{p}.attn_gate"] = attn[:, 2] + weight(ckpt, f"{src}.ada.{s}.attn_gate", (WIDTH,))
        for k, mode in enumerate(("shift", "scale", "gate")):
            v = mlp[:, k] + weight(ckpt, f"{src}.ada.{s}.mlp_{mode}", (WIDTH,))
            out[f"{p}.mlp.{mode}"] = v[None] if mode == "shift" else v
        out[f"{p}.mlp.gate_up.weight"] = torch.cat(
            [weight(ckpt, f"{src}.mlp.{s}.{proj}.weight", (FF, WIDTH)) for proj in ("proj_in_gate", "proj_in")])
        out[f"{p}.mlp.out.weight"] = weight(ckpt, f"{src}.mlp.{s}.proj_out.weight", (WIDTH, FF))
    return out


def edges(ckpt, time, positive):
    # NaPatchIn flattens [dy, dx, c]; Radiance's s2d3d flattens [c, dy, dx].
    w = weight(ckpt, "vid_in.proj.weight", (WIDTH, 132))
    out = {"dit.input_projection.weight": w.reshape(WIDTH, 4, 33).transpose(1, 2).reshape(WIDTH, 132),
           "dit.input_projection.bias": weight(ckpt, "vid_in.proj.bias", (WIDTH,)),
           "dit.positive_hidden": linear(ckpt, positive, "txt_in", WIDTH)}
    # The final AdaSingle reuses the first attention layer's embedding. NaPatchOut emits
    # [dy, dx, c]; d2s3d reads [c, dy, dx].
    w = weight(ckpt, "vid_out.proj.weight", (64, WIDTH))
    b = weight(ckpt, "vid_out.proj.bias", (64,))
    out.update({
        "dit.vid_out.norm": weight(ckpt, "vid_out_norm.weight", (WIDTH,)),
        "dit.vid_out.scale": time[:, 0, 1] + weight(ckpt, "vid_out_ada.out_scale", (WIDTH,)),
        "dit.vid_out.shift": (time[:, 0, 0] + weight(ckpt, "vid_out_ada.out_shift", (WIDTH,)))[None],
        "dit.vid_out.weight": w.reshape(4, 16, WIDTH).transpose(0, 1).reshape(64, WIDTH),
        "dit.vid_out.bias": b.reshape(4, 16).T.reshape(64),
    })
    return out


# ---------------------------------------------------------------- VAE (FP16 -> BF16)

def vae_pair(file, out, prefix, shape):
    for field, dims in (("weight", shape), ("bias", (shape[0],))):
        key = f"{prefix}.{field}"
        t = file.get_tensor(key)
        if tuple(t.shape) != tuple(dims) or t.dtype != torch.float16:
            raise ValueError(f"expected FP16 {key} {dims}, got {t.dtype} {tuple(t.shape)}")
        out["vae." + key] = t.bfloat16()


def vae_residual(file, out, prefix, cin, cout):
    for layer, ch in ((1, cin), (2, cout)):
        vae_pair(file, out, f"{prefix}.norm{layer}", (ch,))
        vae_pair(file, out, f"{prefix}.conv{layer}", (cout, ch, 3, 3, 3))
    if cin != cout:
        vae_pair(file, out, f"{prefix}.conv_shortcut", (cout, cin, 1, 1, 1))
        key = f"vae.{prefix}.conv_shortcut.weight"
        out[key] = out[key].reshape(cout, cin)


def vae_attention(file, out, prefix):
    vae_pair(file, out, f"{prefix}.group_norm", (512,))
    for proj in ("to_q", "to_k", "to_v", "to_out.0"):
        vae_pair(file, out, f"{prefix}.{proj}", (512, 512))


def encoder(file):
    out = {"vae.scaling_factor": torch.tensor([SCALING_FACTOR], dtype=torch.float32)}
    vae_pair(file, out, "encoder.conv_in", (128, 3, 3, 3, 3))
    # gfx1201 loads eight input channels per vector.
    padded = torch.zeros(128, 8, 3, 3, 3, dtype=torch.bfloat16)
    padded[:, :3] = out["vae.encoder.conv_in.weight"]
    out["vae.encoder.conv_in.weight"] = padded
    cin = 128
    for i, cout in enumerate((128, 256, 512, 512)):
        p = f"encoder.down_blocks.{i}"
        vae_residual(file, out, f"{p}.resnets.0", cin, cout)
        vae_residual(file, out, f"{p}.resnets.1", cout, cout)
        if i < 3:
            vae_pair(file, out, f"{p}.downsamplers.0.conv", (cout, cout, 3 if i else 1, 3, 3))
            if not i:
                key = f"vae.{p}.downsamplers.0.conv.weight"
                out[key] = out[key].squeeze(2)
        cin = cout
    vae_residual(file, out, "encoder.mid_block.resnets.0", 512, 512)
    vae_attention(file, out, "encoder.mid_block.attentions.0")
    vae_residual(file, out, "encoder.mid_block.resnets.1", 512, 512)
    vae_pair(file, out, "encoder.conv_norm_out", (512,))
    vae_pair(file, out, "encoder.conv_out", (32, 512, 3, 3, 3))
    return out


def decoder(file, temporal):
    out = {"vae.inverse_scaling_factor": torch.tensor([1.0 / SCALING_FACTOR], dtype=torch.float32)}
    vae_pair(file, out, "decoder.conv_in", (512, 16, 3, 3, 3))
    for b in (0, 1):
        vae_residual(file, out, f"decoder.mid_block.resnets.{b}", 512, 512)
    vae_attention(file, out, "decoder.mid_block.attentions.0")
    cin = 512
    for i, ch in enumerate((512, 512, 256, 128)):
        for j in range(3):
            vae_residual(file, out, f"decoder.up_blocks.{i}.resnets.{j}", cin, ch)
            cin = ch
        if i == 3:
            break
        ratio = 2 if i < 2 else 1
        p = f"decoder.up_blocks.{i}.upsamplers.0"
        vae_pair(file, out, p + ".conv", (ch, ch, 3, 3, 3))
        vae_pair(file, out, p + ".upscale_conv", (ch * 4 * ratio, ch, 1, 1, 1))
        # Source (dy, dx, dt, c) -> d2s3d (c, dt, dy, dx). A still keeps temporal phase zero.
        for field in ("weight", "bias"):
            key = f"vae.{p}.upscale_conv.{field}"
            t = out[key].reshape(2, 2, ratio, ch, -1)
            if not temporal:
                t = t[:, :, :1]
            t = t.permute(3, 2, 0, 1, 4).reshape(-1, t.shape[-1]).contiguous()
            out[key] = t if field == "weight" else t.flatten()
    vae_pair(file, out, "decoder.conv_norm_out", (128,))
    vae_pair(file, out, "decoder.conv_out", (3, 128, 3, 3, 3))
    return out


# ---------------------------------------------------------------- package

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path, help="seedvr2_ema_3b_fp8_e4m3fn.safetensors")
    p.add_argument("vae", type=Path, help="ema_vae_fp16.safetensors")
    p.add_argument("positive", type=Path, help="pos_emb.pt")
    p.add_argument("stage", type=Path, help="new directory for the converted shards")
    p.add_argument("-o", "--output", type=Path, required=True, help="the .rad package")
    p.add_argument("--tile-side", type=int, default=1024, help="restoration tile side in pixels (multiple of 16)")
    p.add_argument("--clip-frames", type=int, default=1, help="longest fresh clip; 1 serves stills only")
    p.add_argument("--seed", type=int, default=0, help="noise seed every tile uses (unsigned 64-bit)")
    p.add_argument("--rad-convert", default="rad-convert")
    p.add_argument("--home", help="Radiance home with the seedvr2_3b_still plugin")
    args = p.parse_args()
    if not (16 <= args.tile_side <= 4096 and args.tile_side % 16 == 0):
        p.error("--tile-side must be a multiple of 16 within 4096")
    if not 1 <= args.clip_frames <= 2**31 - 1 or not 0 <= args.seed < 2**64:
        p.error("--clip-frames must fit a positive int32 and --seed an unsigned 64-bit word")
    for path, want in ((args.model, MODEL_SHA256), (args.vae, VAE_SHA256), (args.positive, POSITIVE_SHA256)):
        if digest(path) != want:
            raise SystemExit(f"{path}: expected SHA-256 {want}")

    args.stage.mkdir()
    positive = torch.load(BytesIO(args.positive.read_bytes()), map_location="cpu", weights_only=True)
    with safe_open(args.model, framework="pt", device="cpu") as ckpt:
        time = timestep(ckpt)
        save_file(edges(ckpt, time, positive), args.stage / "dit-edges.safetensors")
        for i in range(BLOCKS):
            # One shard a block keeps peak memory to a single block's BF16 weights.
            save_file(block(ckpt, time, i), args.stage / f"dit-block-{i:02d}.safetensors")
            print(f"block {i}", flush=True)
    with safe_open(args.vae, framework="pt", device="cpu") as file:
        save_file(encoder(file), args.stage / "vae-encoder.safetensors")
        save_file(decoder(file, args.clip_frames > 1), args.stage / "vae-decoder.safetensors")
    config = args.stage / "config"
    config.mkdir()
    (config / "config.json").write_text(json.dumps({
        "model_type": "seedvr2_3b_still", "num_hidden_layers": BLOCKS, "hidden_size": WIDTH,
        "num_attention_heads": 20, "intermediate_size": FF, "vocab_size": 1}))

    rows = (args.tile_side // 16) ** 2
    frames = args.clip_frames
    max_tokens = rows if frames == 1 else TEXT_ROWS + rows * (1 + (frames + 2) // 4)
    stage = args.stage
    cmd = [args.rad_convert, stage / "vae-encoder.safetensors", "--config", config]
    for shard in [stage / "vae-decoder.safetensors", *sorted(stage.glob("dit-*.safetensors"))]:
        cmd += ["--add", shard]
    # Radiance stores integer metadata as signed 64-bit values.
    seed = args.seed if args.seed < 2**63 else args.seed - 2**64
    cmd += ["--arch", "seedvr2_3b_still", "--kernels", "ref", "--set", "radiance.text=none",
            "--set", f"seedvr2.tile_side={args.tile_side}", "--set", f"seedvr2.seed={seed}",
            "--set", f"restoration.clip_frames={frames}", "--max-tok", str(max_tokens), "-o", args.output]
    if args.home:
        cmd += ["--home", args.home]
    subprocess.run([str(c) for c in cmd], check=True)


if __name__ == "__main__":
    main()
