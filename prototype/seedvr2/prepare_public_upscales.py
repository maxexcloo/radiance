"""Build multipart media fixtures from a qualified SeedVR2 request replay directory."""
import argparse
import shutil
import subprocess
from pathlib import Path

from PIL import Image


def prepare(requests, output):
    output.mkdir(parents=True, exist_ok=True)
    for src, dst in (("request2/source.mov", "source.mov"), ("request2/result.mp4", "expected.mp4"),
                     ("request2/result.rgb", "expected.rgb"), ("still/expected.rgb", "still.rgb")):
        shutil.copyfile(requests / src, output / dst)
    Image.frombytes("RGB", (16, 16), (requests / "still/source.rgb").read_bytes()).save(output / "source.png")

    def ffmpeg(name, *args):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-threads", "1", "-i", output / "source.mov",
                        *args, output / name], check=True)

    ffmpeg("audio.mov", "-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono", "-map", "0:v", "-map", "1:a",
           "-c:v", "copy", "-c:a", "pcm_s16le", "-shortest")
    tone = "sine=frequency=997:sample_rate=48000:duration=0.583333"
    ffmpeg("aac.mov", "-f", "lavfi", "-i", tone, "-map", "1:a", "-map", "0:v",
           "-c:v", "copy", "-c:a", "aac", "-metadata:s:a", "language=eng")
    ffmpeg("aac-last.mov", "-f", "lavfi", "-i", "sine=frequency=739:sample_rate=44100:duration=0.5",
           "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-ac", "2", "-metadata:s:a", "language=eng")
    ffmpeg("ambiguous.mov", "-i", output / "aac.mov", "-map", "0:v", "-map", "1:a", "-map", "1:a", "-c", "copy")
    ffmpeg("offset.mov", "-itsoffset", "0.125", "-i", output / "aac.mov", "-map", "0:v", "-map", "1:a", "-c", "copy")
    ffmpeg("vfr.mov", "-vf", "settb=1/12288,setpts='if(eq(N,2),PTS+512,PTS)'", "-enc_time_base", "1/12288",
           "-fps_mode", "passthrough", "-c:v", "png", "-threads", "1")
    ffmpeg("long.mov", "-vf", "tpad=stop_mode=clone:stop=1", "-c:v", "png", "-threads", "1")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-r", "24000/1001", "-threads", "1", "-i",
                    output / "source.mov", "-c:v", "png", "-threads", "1", output / "fractional.mov"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests", type=Path)
    parser.add_argument("output", type=Path)
    prepare(**vars(parser.parse_args()))
