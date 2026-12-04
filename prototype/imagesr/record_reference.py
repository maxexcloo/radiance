"""Record synthetic CPU fixtures from the pinned Kandinsky ImageSR pipeline."""
import argparse
import json
from pathlib import Path

import torch
from diffusers import AutoencoderKL
from safetensors.torch import save_file

from kandinsky_image_sr import KandinskyImageSRPipeline

CASES = {
    "one-tile-x1": (1024, 1024, 1),
    "odd-x2": (183, 241, 2),
    "overlap-x4": (191, 449, 4),
}


def source(height, width):
    y = torch.arange(height)[:, None]
    x = torch.arange(width)[None, :]
    return torch.stack(
        ((3 * x + 5 * y) % 256, (x ^ y) % 256, (7 * (x // 9 + y // 5)) % 256)
    ).to(torch.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--vae-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)

    if args.vae_only:
        vae = AutoencoderKL.from_pretrained(
            args.weights / "vae", dtype=torch.bfloat16, local_files_only=True
        )
        pixels = source(64, 80).float().div(255)
        with torch.inference_mode():
            vae_input = (2 * pixels[None] - 1).bfloat16()
            encoded = vae.encode(vae_input).latent_dist.mode()
            decoded = vae.decode(encoded).sample
        save_file(
            {"input": vae_input.contiguous(), "mode": encoded.contiguous(), "decoded": decoded.contiguous()},
            args.output / "vae-64x80.safetensors",
        )
        return

    pipe = KandinskyImageSRPipeline.from_pretrained(
        args.weights, dtype=torch.bfloat16, local_files_only=True
    )
    if next(pipe.transformer.visual_embeddings.parameters()).dtype != torch.bfloat16:
        raise RuntimeError("Expected BF16 visual weights")
    pipe._autocast = lambda device, dtype: torch.autocast(device.type, dtype=dtype)

    encode, decode = pipe._encode, pipe._decode
    for name, (height, width, factor) in CASES.items():
        path = args.output / f"{name}.safetensors"
        if path.exists():
            continue
        image = source(height, width)
        tiles = []
        tensors = {"source": image.contiguous()}

        def keep(key, tensor):
            tensors[f"tile.{len(tiles) - 1}.{key}"] = tensor.detach().contiguous().clone()

        def capture_encode(pixels, device):
            tiles.append(1)
            keep("pixels", pixels)
            latents = encode(pixels, device)
            keep("encoded", latents)
            return latents

        def capture_decode(latents):
            keep("corrected", latents)
            decoded = decode(latents)
            keep("decoded", decoded)
            return decoded

        pipe._encode, pipe._decode = capture_encode, capture_decode
        handle = pipe.transformer.register_forward_hook(
            lambda _module, _args, output: keep("prediction", output)
        )
        try:
            with torch.inference_mode():
                result = pipe(image, upscale_factor=factor, output_type="pt")
        finally:
            handle.remove()
            pipe._encode, pipe._decode = encode, decode
        tensors["output"] = result.images.contiguous()
        metadata = dict(factor=str(factor), tiles=str(len(tiles)), torch=str(torch.__version__),
                        timestep=str(pipe.default_timestep(factor)), device="cpu")
        pending = path.with_suffix(".part")
        save_file(tensors, pending, metadata=metadata)
        pending.rename(path)
        print(json.dumps({"case": name, "shape": list(result.images.shape), **metadata}), flush=True)


if __name__ == "__main__":
    main()
