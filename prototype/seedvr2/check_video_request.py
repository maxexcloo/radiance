"""Prepare lossless seven-frame request inputs and independent Pillow resize expectations."""
import argparse
import subprocess
from pathlib import Path

from PIL import Image


def prepare(source, output):
    frame_bytes = 32 * 16 * 3
    raw = source.read_bytes()
    assert len(raw) == 7 * frame_bytes
    frames = [Image.frombytes("RGB", (32, 16), raw[i:i + frame_bytes]) for i in range(0, len(raw), frame_bytes)]
    for factor in (1, 2):
        directory = output / f"request{factor}"
        directory.mkdir(parents=True, exist_ok=True)
        width, height = 32 // factor, 16 // factor
        low = [f.resize((width, height), Image.Resampling.LANCZOS) for f in frames]
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
                        "-video_size", f"{width}x{height}", "-framerate", "12", "-i", "pipe:0", "-c:v", "png", "-threads", "1",
                        "-f", "mov", directory / "source.mov"], input=b"".join(f.tobytes() for f in low), check=True)
        (directory / "resized.rgb").write_bytes(
            b"".join(f.resize((32, 16), Image.Resampling.LANCZOS).tobytes() for f in low))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    prepare(**vars(parser.parse_args()))
