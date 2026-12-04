"""Replay layers 10 and 31 independently on the same explicit 19×29 hidden fixture."""
import argparse
import ctypes
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors import safe_open
from safetensors.torch import load_file, save

from prototype.seedvr2.check_block0_input import reference_timestep
from prototype.seedvr2.check_mmrope import geometry
from prototype.seedvr2.check_nadit_blocks import (
    check_native_stages,
    digest,
    reference_block,
    trace_blocks,
)
from prototype.seedvr2.fetch_block0_fixture import SHARD_SHA256
from prototype.seedvr2.prepare_block0_input import timestep
from prototype.seedvr2.prepare_nadit_block import write_block


def check(build, library, time_source, hidden, block10, block31, output):
    assert digest(hidden) == "962a6c31c075cece23e62e231724119bee683c02011d8e62a8b09c5d5c5fb2f3"
    rows = load_file(hidden)
    inputs = {"dit.hidden": rows["vid.hidden"], "dit.txt_hidden": rows["txt.hidden"]}
    incoming = {"vid": rows["vid.hidden"], "txt": rows["txt.hidden"]}
    ref_time = reference_timestep(load_file(time_source))
    with safe_open(time_source, framework="pt", device="cpu") as src:
        time = timestep(src)
    cpu = ctypes.CDLL(str(library.resolve()))
    output.mkdir()
    for index, source, ys, xs in ((10, block10, [0, 17, 19], [0, 25, 29]),
                                  (31, block31, [0, 8, 19], [0, 12, 29])):
        assert digest(source) == SHARD_SHA256[index]
        layout = geometry(ys, xs)
        print(f"Block {index} on explicit block-one hidden inputs, visual window lengths {layout[2]}.", flush=True)
        with TemporaryDirectory(dir=output) as directory:
            shard = Path(directory) / "block.safetensors"
            write_block(source, index, time, shard)
            names = trace_blocks(build / "trace", build / "block.so", cpu, load_file(shard), inputs, [layout], index, 19, 29)
        raw = load_file(source)
        check_native_stages(raw, index, incoming, ref_time, layout, names)
        for high_precision in (False, True):
            reference_block(raw, index, incoming, ref_time, layout, names, high_precision)
        result = {b + ".hidden": names[f"dit.block{index}.{b}.output"][:len(x)] for b, x in incoming.items()}
        with (output / f"block{index}_19x29.safetensors").open("xb") as f:
            f.write(save(result))
        del names, raw, result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "library", "time_source", "hidden", "block10", "block31", "output"):
        p.add_argument(name, type=Path)
    check(**vars(p.parse_args()))
