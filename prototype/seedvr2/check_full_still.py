"""Replay the 48×32 still from the offline visual-head host through all 32 native NaDiT blocks."""
import argparse
import ctypes
import json
import resource
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from prototype.seedvr2.block_schema import BLOCKS
from prototype.seedvr2.check_block0_input import reference_timestep
from prototype.seedvr2.check_mmrope import geometry
from prototype.seedvr2.check_nadit_blocks import reference_block, trace_blocks
from prototype.seedvr2.check_patch_input import replay
from prototype.seedvr2.prepare_block0_input import fixed_positive
from prototype.seedvr2.fetch_block0_fixture import MODEL_SHA256, digest


def read_bf16(path, shape):
    return torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.bfloat16).reshape(shape)


def write_bf16(path, tensor):
    path.write_bytes(tensor.contiguous().view(torch.uint8).numpy().tobytes())


def errors(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == torch.bfloat16
    difference = actual.float() - expected.float()
    assert torch.isfinite(difference).all()
    return {"relative_l2": float(difference.norm() / expected.float().norm()),
            "max_abs": float(difference.abs().max()), "exact": int((actual == expected).sum()),
            "elements": actual.numel()}


def run(source, positive, model, build, patch, still, output):
    index = json.loads((model / "model.safetensors.index.json").read_text())
    assert index["metadata"]["source_sha256"] == digest(source) == MODEL_SHA256
    owners = index["weight_map"]

    def shard(key):
        return load_file(model / owners[key])

    library = ctypes.CDLL(str((build / "libmmrope_ref.so").resolve()))
    # These two native host buffers are scaled encoded LQ and its matched shared noise in THWC.
    height, width = 2, 3
    noise, lq = [read_bf16(still / (name + ".bf16"), (1, 2 * height, 2 * width, 16))
                 for name in ("shared-noise", "encoded")]
    _, visual = replay(patch / "trace", patch / "patch_input.so", library, shard("dit.input_projection.weight"), noise, lq)
    native = {"vid": visual, "txt": shard("dit.positive_hidden")["dit.positive_hidden"]}
    with safe_open(source, framework="pt", device="cpu") as raw:
        patches = torch.cat([noise, lq, torch.ones_like(lq[..., :1])], dim=-1)
        patches = patches.reshape(height, 2, width, 2, 33).permute(0, 2, 1, 3, 4).reshape(-1, 132)
        current = {"vid": F.linear(patches.float(), raw.get_tensor("vid_in.proj.weight").float(),
                                   raw.get_tensor("vid_in.proj.bias").float()).bfloat16(),
                   "txt": F.linear(fixed_positive(positive), raw.get_tensor("txt_in.weight").bfloat16(),
                                   raw.get_tensor("txt_in.bias").bfloat16())}
        time = reference_timestep({k: raw.get_tensor(k) for k in raw.keys() if k.startswith("emb_in.")})
    assert torch.equal(native["txt"], current["txt"])
    assert torch.all((native["vid"] == current["vid"]) | (native["vid"] == torch.nextafter(current["vid"], native["vid"])))
    continuous = {"bf16_sdpa": current, "fp64_attention": current}
    # Both window modes clip to one window at this image size.
    layout = geometry([0, height], [0, width])
    output.mkdir()
    for i in BLOCKS:
        prefix = f"dit.block{i}"
        weights = shard(prefix + ".rotary_coefficients")
        names = trace_blocks(build / "trace", build / "block.so", library, weights,
                             {"dit.hidden": native["vid"], "dit.txt_hidden": native["txt"]}, [layout], i, height, width)
        del weights
        with safe_open(source, framework="pt", device="cpu") as src:
            raw = {k: src.get_tensor(k) for k in src.keys() if k.startswith(f"blocks.{i}.")}
        report = {}
        for mode, incoming in [("local_fp64_attention", native), *continuous.items()]:
            stages = {}

            def measure(name, actual, expected, local_limit):
                stages[name] = errors(actual, expected)
                # Isolate local operator errors from BF16 divergence accumulated in the two continuous references.
                if mode == "local_fp64_attention":
                    assert stages[name]["relative_l2"] <= local_limit, (name, stages[name])

            result = reference_block(raw, i, incoming, time, layout, names, mode != "bf16_sdpa", measure)
            report[mode] = stages
            if mode in continuous:
                continuous[mode] = result
        del raw
        native = {key: names[f"{prefix}.{key}.output"][:len(rows)].clone() for key, rows in native.items()}
        del names
        with (output / "blocks.jsonl").open("a") as log:
            print(json.dumps({"block": i, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                              "stages": report}), file=log)
        print(f"Block {i:02d}, continuous visual relative L2 {errors(native['vid'], continuous['bf16_sdpa']['vid'])['relative_l2']:.7g}", flush=True)
    for label, result in [("native", native), *continuous.items()]:
        for branch, tensor in result.items():
            write_bf16(output / f"{label}-{branch}.bf16", tensor)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "positive", "model", "build", "patch", "still", "output"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
