"""Compare the retained public upscale content against both source track orders."""
import argparse
import json
import subprocess
from fractions import Fraction
from pathlib import Path


def probe(path):
    return json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-show_packets", "-show_data_hash",
        "sha256", "-of", "json", path,
    ]))


def pcm(path):
    return subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", path, "-map", "0:a", "-f", "s16le", "-",
    ])


def packets(media, kind):
    return [packet for packet in media["packets"] if packet["codec_type"] == kind]


def video_clock(media):
    video = next(s for s in media["streams"] if s["codec_type"] == "video")
    tick = Fraction(video["time_base"])
    return sorted((p["pts"] * tick, p["duration"] * tick) for p in packets(media, "video"))


def check(directory):
    gold = probe(directory / "expected.mp4")
    for name, index in (("aac", 0), ("aac-last", 1)):
        source, output = (directory / f"{name}.{extension}" for extension in ("mov", "mp4"))
        before, after = probe(source), probe(output)
        for media in (before, after):
            assert len(media["streams"]) == 2 and media["streams"][index]["codec_type"] == "audio"
        a, b = before["streams"][index], after["streams"][index]
        for field in ("index", "profile", "codec_name", "sample_rate", "channels", "channel_layout",
                      "extradata_hash", "time_base", "start_pts", "duration_ts", "nb_frames", "disposition"):
            assert a[field] == b[field], (name, field)
        assert a["tags"]["language"] == b["tags"]["language"] == "eng"
        source_packets, result_packets = packets(before, "audio"), packets(after, "audio")
        assert len(result_packets) == int(a["nb_frames"])
        for left, right in zip(source_packets, result_packets, strict=True):
            for field in ("pts", "dts", "duration", "flags", "side_data_list", "data_hash"):
                assert left.get(field) == right.get(field), (name, field, left["pts"])
        samples = pcm(output)
        sample_count = (28000, 22050)[index]
        assert samples == pcm(source) and len(samples) == sample_count * b["channels"] * 2 and any(samples)
        assert video_clock(before) == video_clock(after) == video_clock(gold)
        assert [p["data_hash"] for p in packets(after, "video")] == [p["data_hash"] for p in packets(gold, "video")]
        print(f"{name}: track {index}, {len(result_packets)} identical AAC packets, {sample_count} identical PCM frames, 7 matching video packets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    check(parser.parse_args().directory)
