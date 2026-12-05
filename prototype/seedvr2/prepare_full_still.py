"""Stream the pinned 3B checkpoint into indexed native shards for one-step fixed-positive stills."""
import argparse
import json
import math
import resource
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

from prototype.seedvr2.block_schema import BLOCKS
from prototype.seedvr2.fetch_block0_fixture import MODEL_BYTES, MODEL_SHA256, digest
from prototype.seedvr2.plan_nadit_blocks import inspect
from prototype.seedvr2.prepare_block0_input import POSITIVE_SHA256, fixed_positive, linear, timestep
from prototype.seedvr2.prepare_nadit_block import write_block
from prototype.seedvr2.prepare_patch_input import convert as write_patch
from prototype.seedvr2.prepare_visual_head import convert as write_head


def convert(source, positive, build, output):
    if source.stat().st_size != MODEL_BYTES or digest(source) != MODEL_SHA256:
        raise ValueError("expected the immutable 3B E4M3FN checkpoint at 09ced710")
    expected = inspect(source, build)
    expected.update({name: ("bf16", shape) for name, shape in {
        "dit.input_projection.weight": (2560, 132), "dit.input_projection.bias": (2560,),
        "dit.positive_hidden": (58, 2560), "dit.vid_out.norm": (2560,), "dit.vid_out.scale": (2560,),
        "dit.vid_out.shift": (1, 2560), "dit.vid_out.weight": (64, 2560), "dit.vid_out.bias": (64,),
    }.items()})
    # A failed run leaves its finished shards available for inspection.
    stage = output.with_name(output.name + ".partial")
    if output.exists():
        raise FileExistsError(output)
    stage.mkdir()
    with safe_open(source, framework="pt", device="cpu") as checkpoint:
        time = timestep(checkpoint)
        text = linear(checkpoint, fixed_positive(positive), "txt_in", 2560)
    save_file({"dit.positive_hidden": text}, stage / "positive.safetensors")
    write_patch(source, stage / "patch.safetensors")
    write_head(source, time, stage / "head.safetensors")
    for i in BLOCKS:
        write_block(source, i, time, stage / f"block-{i:02d}.safetensors")
        print(f"Converted block {i}", flush=True)

    total = 0
    owners = {}
    sums = []
    for shard in sorted(stage.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as f:
            for name in f.keys():
                view = f.get_slice(name)
                dtype, shape = expected[name]
                assert (view.get_dtype().lower(), tuple(view.get_shape())) == (dtype, shape)
                assert name not in owners, name
                owners[name] = shard.name
                total += math.prod(shape) * {"f32": 4, "bf16": 2}[dtype]
        sums.append(f"{digest(shard)}  {shard.name}\n")
    assert owners.keys() == expected.keys()
    index = stage / "model.safetensors.index.json"
    metadata = {"total_size": total, "source_sha256": MODEL_SHA256, "timestep": 1000,
                "positive_sha256": POSITIVE_SHA256}
    index.write_text(json.dumps({"metadata": metadata, "weight_map": owners}, indent=2, sort_keys=True) + "\n")
    sums.append(f"{digest(index)}  {index.name}\n")
    (stage / "SHA256SUMS").write_text("".join(sums))
    stage.rename(output)
    print(f"Peak process RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss} KiB")
    print(f"{len(owners)} unique weights, {len(sums)-1} shards, {total} payload bytes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "positive", "build", "output"):
        p.add_argument(name, type=Path)
    convert(**vars(p.parse_args()))
