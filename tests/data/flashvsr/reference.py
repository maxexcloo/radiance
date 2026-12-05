"""Prepare the 9- or 17-frame CPU replay fixture or evaluate it with the pinned upstream StreamRunner.

Usage: python reference.py {prepare,reference} UPSTREAM_CHECKOUT MODEL_DIR FIXTURE_DIR
Install upstream CPU dependencies in the reference environment. Model files are external.
"""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("action", choices=("prepare", "reference"))
for arg in ("upstream", "weights", "fixture"):
    parser.add_argument(arg, type=Path)
parser.add_argument("--trace", type=Path, help="save first-chunk BF16 boundaries and stop before decoding")
parser.add_argument("--frames", type=int, choices=(9, 17), default=9)
parser.add_argument("--reset-kv", action="store_true", help="discard only DiT KV before the second chunk")
parser.add_argument("--decode-latent", type=Path, nargs=2, metavar=("LATENT", "RGB"),
                    help="decode a saved BF16 latent with the nine-frame fixture")
args = parser.parse_args()
if args.decode_latent and (args.action != "reference" or args.frames != 9 or args.reset_kv or args.trace):
    parser.error("--decode-latent requires the nine-frame RGB reference")
if args.reset_kv and (args.action != "reference" or args.frames != 17 or args.trace):
    parser.error("--reset-kv requires the 17-frame RGB reference")
if args.trace and args.frames != 9:
    parser.error("--trace requires the nine-frame fixture")
if args.trace and args.action != "reference":
    parser.error("--trace requires reference")
pin = "b515ffc6dba57fdc9ad84c66cadd87d05f27590a"
if subprocess.check_output(["git", "-C", args.upstream, "rev-parse", "HEAD"], text=True).strip() != pin:
    raise ValueError("FlashVSR_Plus source must be at " + pin)
sys.path.insert(0, str(args.upstream.resolve()))
from inference.decoders import TinyDecoder
from inference.decoders.tiny_model import TAEHV
from inference.loading.model_bundle import FlowMatchInferenceScheduler, ModelBundle
from inference.output import tensor_to_uint8_frame
from inference.preprocessing import repeat_last_frame
from inference.preprocessing.input import pil_center_crop_resize
from inference.presets import stream_config_for_mode
from inference.runners.stream import StreamRunner
from models import BlockReplacementConfig, FlashVSRDiT, FlashVSRModelConfig, LQProjectionConfig
from safetensors import safe_open
from torch.nn.attention import sdpa_kernel, SDPBackend

torch.set_num_threads(1)
args.fixture.mkdir(exist_ok=True, parents=True)
prompt_path = args.upstream / "prompt_tensor/posi_prompt.pth"
if hashlib.sha256(prompt_path.read_bytes()).hexdigest() != "4601107a11e4e11a936a6b79df579e54dbc99872132bf542151f0ffd65b4b1ef":
    raise ValueError("released prompt checksum mismatch")
prompt = torch.load(prompt_path, weights_only=True, map_location="cpu").reshape(1, 512, 4096)
cfg = stream_config_for_mode("turbo", device="cpu", seed=1, hardware_profile="generic",
                             tiny_decoder_mode="parallel", tiny_decoder_channels_last=False)
if args.action == "prepare":
    path = args.upstream / "examples/case_0.mp4"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "21ba41fe5e11d15f62b7ee98424bb97e6f797e7d69aad229bc81ba7f1896bd30":
        raise ValueError("released example checksum mismatch")
    raw = subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-threads", "1", "-i", str(path),
                                   "-frames:v", str(args.frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "-threads", "1", "-"])
    video = np.frombuffer(raw, dtype=np.uint8).reshape(args.frames, 1080, 1920, 3)
    rgb = pil_center_crop_resize(video, 128, 128, resample=Image.Resampling.BICUBIC)
    rgb.tofile(args.fixture / "input.rgb")
    prompt.bfloat16().contiguous().view(torch.uint16).numpy().tofile(args.fixture / "prompt.bf16")
    generator = torch.Generator().manual_seed(cfg.seed)
    with (args.fixture / "noise.bf16").open("wb") as file:
        for _ in range(1 if args.frames == 9 else 2):
            noise = torch.randn(1, 16, 4, 16, 16, generator=generator, dtype=torch.bfloat16)
            noise.view(torch.uint16).numpy().tofile(file)
    sys.exit(0)

class StreamedCPUModel(FlashVSRDiT):
    def forward_stream(self, *inputs, state, **kwargs):
        if args.reset_kv and state.chunk_index == 1:
            state.attention_cache.clear()
            state.attention_cache_ready_events.clear()
        return super().forward_stream(*inputs, state=state, **kwargs)

    def to(self, device):
        # StreamRunner moves the whole DiT to CPU for decoding, then back.
        # Resident parameters are already on CPU and unloaded blocks have no storage.
        if torch.device(device).type != "cpu":
            raise ValueError("this reference runs on CPU")
        return self

def load_decoder(tiny):
    sd = torch.load(args.weights / "TCDecoder.ckpt", map_location="cpu", weights_only=True, mmap=True)
    tiny.load_state_dict({k: v.bfloat16() for k, v in sd.items()}, strict=True, assign=True)

def input_video():
    rgb = np.fromfile(args.fixture / "input.rgb", dtype=np.uint8).reshape(args.frames, 128, 128, 3)
    return torch.from_numpy(rgb).float().div(127.5).sub(1).permute(3, 0, 1, 2).unsqueeze(0)

with torch.device("meta"):
    tiny = TAEHV(None, channels=[512, 256, 128, 128], latent_channels=784)

if args.decode_latent:
    latent_path, output_path = args.decode_latent
    with torch.inference_mode():
        z = torch.from_numpy(np.fromfile(latent_path, dtype=np.uint16)).view(torch.bfloat16).reshape(1, 16, 4, 16, 16)
        load_decoder(tiny)
        decoder = TinyDecoder(tiny.eval(), parallel_mode="parallel", channels_last=False)
        decoded = decoder.decode(z, lq_video=repeat_last_frame(input_video(), 13), stream=True).video
        assert decoded.shape == (1, 3, 13, 128, 128) and decoded.isfinite().all()
        with output_path.open("xb") as output:
            np.stack([tensor_to_uint8_frame(frame) for frame in decoded[0, :, :9].transpose(0, 1)]).tofile(output)
    sys.exit(0)

with torch.device("meta"):
    dit = StreamedCPUModel(FlashVSRModelConfig(attention=cfg.attention_config(),
                      lq_projection=LQProjectionConfig(num_injection_layers=1),
                      replacement=BlockReplacementConfig(layers=cfg.replacement_layers)))

def bind(module, checkpoint, prefix):
    module.load_state_dict({k: checkpoint.get_tensor(prefix + k).bfloat16() for k in module.state_dict()},
                           strict=True, assign=True)

class TraceComplete(Exception):
    pass

def capture(name, value):
    value.detach().contiguous().view(torch.uint16).numpy().tofile(args.trace / (name + ".bf16"))

def streamed(block, weights, prefix):
    forward = block.forward_stream
    def evaluate(*inputs, **kwargs):
        if args.trace and prefix == "blocks.0.":
            capture("conditioned", inputs[0])
            capture("text", inputs[1])
            capture("modulation", inputs[2])
        bind(block, weights, prefix)
        try:
            result = forward(*inputs, **kwargs)
            if args.trace:
                capture(prefix.rstrip("."), result[0])
            return result
        finally:
            block.to("meta")
    return evaluate

with torch.inference_mode(), safe_open(args.weights / "dit.safetensors", framework="pt") as weights:
    for name, module in dit.named_children():
        if name == "blocks":
            for i, block in enumerate(module):
                block.forward_stream = streamed(block, weights, f"blocks.{i}.")
        elif name == "LQ_proj_in":
            with safe_open(args.weights / "lq_proj_in.safetensors", framework="pt") as q:
                bind(module, q, "")
        else:
            bind(module, weights, name + ".")
    scheduler = FlowMatchInferenceScheduler(5)
    if args.trace:
        args.trace.mkdir()
        grids = iter(range(4))
        def save_grid(module, inputs, output):
            capture("lq." + str(next(grids)), output)
        dit.LQ_proj_in.linear_layers[0].register_forward_hook(save_grid)
        step = scheduler.step
        def save_latent(*args):
            capture("latent", step(*args))
            raise TraceComplete
        scheduler.step = save_latent
    else:
        load_decoder(tiny)
    bundle = ModelBundle(dit, TinyDecoder(tiny, parallel_mode="parallel", channels_last=False),
                         scheduler, prompt).eval()
    video = input_video()
    with sdpa_kernel(SDPBackend.MATH):
        try:
            result = StreamRunner(cfg, bundle).run(video, None).video
        except TraceComplete:
            sys.exit(0)
    assert result.shape == (1, 3, args.frames, 128, 128) and result.isfinite().all()
    frames = [tensor_to_uint8_frame(frame) for frame in result[0].transpose(0, 1)]
    np.stack(frames).tofile(args.fixture / ("reference-reset-kv.rgb" if args.reset_kv else "reference.rgb"))
