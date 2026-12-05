"""Compare native 3B clip geometry to the pinned indexing functions and the verified still layout."""
import argparse
import ast
import itertools
import math
import os
import shlex
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import torch

SOURCE = "f7362118d67db1045f4374428a0f5c814c7d0b7a"
STILL = "aa168cc3c089e7a77bce4155ecc73a0b943b3a04"
TEXT = 58


def contents(repo, revision, path):
    return subprocess.check_output(["git", "-C", repo, "show", f"{revision}:{path}"])


def reference(repo):
    # Execute only the pure shape/index functions. The runner and model are never loaded.
    base = "src/models/dit_3b/"
    scope = {"torch": torch, "Tuple": tuple, "Callable": Callable, "List": list,
             "chain": itertools.chain, "math": math, "ceil": math.ceil}
    functions = {
        "window.py": {"get_window_op", "make_720Pwindows_bysize", "make_shifted_720Pwindows_bysize"},
        "na.py": {"_tensor_split", "flatten", "unflatten", "window", "window_idx", "repeat_concat_idx"},
        "rope.py": {"get_freqs"},
    }
    for file, names in functions.items():
        tree = ast.parse(contents(repo, SOURCE, base + file))
        selected = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names]
        assert {n.name for n in selected} == names
        for n in selected:
            n.decorator_list = []  # Skip get_freqs' torch.compile control decorator on CPU.
        exec(compile(ast.Module(selected, []), file, "exec"), scope)  # noqa: S102 -- immutable source above
    return SimpleNamespace(**scope)


def build(repo, directory):
    includes = directory / "still"
    includes.mkdir()
    for header in ("mmrope.h", "block_weights.h", "still_windows.h"):
        (includes / header).write_bytes(contents(repo, STILL, "prototype/seedvr2/" + header))
    (directory / "arch").symlink_to(repo / "arch/common", target_is_directory=True)
    executable = directory / "check_temporal_windows"
    subprocess.run([*shlex.split(os.environ.get("CXX", "c++")), "-std=c++20", "-O2",
                    "-I", includes, "-I", directory, "-I", repo / "abi",
                    repo / "prototype/seedvr2/check_temporal_windows.cpp", "-o", executable], check=True)
    return executable


def axis_labels(*dims):
    # Tag each lookup-table entry with its indices, so the pinned get_freqs exposes its positions.
    return torch.stack(torch.meshgrid(*(torch.arange(n) for n in dims), indexing="ij"), dim=-1)


def check(executable, ref, shape, shifted, projection=None):
    rows = shape[0] * shape[1] * shape[2]
    raster = torch.arange(rows)
    window = ref.get_window_op("720pswin_by_size_bysize" if shifted else "720pwin_by_size_bysize")
    slices = window(shape, (4, 3, 3))
    pack, reverse, shapes, count = ref.window_idx(torch.tensor([shape]), lambda x: [x[s] for s in slices])
    gather = pack(raster)
    lengths = shapes.prod(-1)
    concat, unconcat = ref.repeat_concat_idx(lengths, torch.tensor([TEXT]), count)
    route = concat(raster, -1 - torch.arange(TEXT))
    offsets = torch.nn.functional.pad((lengths + TEXT).cumsum(0), (1, 0))
    positions, text = ref.get_freqs(SimpleNamespace(get_axial_freqs=axis_labels), shapes,
                                    torch.full((len(shapes), 1), TEXT))
    assert torch.equal(text, torch.arange(TEXT)[:, None].expand(-1, 3).repeat(len(shapes), 1))

    cmd = [executable, *map(str, shape), str(int(shifted))]
    result = subprocess.check_output([*cmd, str(len(route))], text=True)
    values = {}
    for line in result.splitlines():
        key, *numbers = line.split()
        values[key] = torch.tensor(list(map(int, numbers)))
    expected = {"rows": gather, "shapes": shapes.flatten(), "joint": route, "cu": offsets,
                "text_cu": torch.arange(TEXT + 1) * count, "max_seqlen": (lengths + TEXT).max().view(1),
                **dict(zip(("time", "height", "width"), positions.T))}
    for key, tensor in expected.items():
        torch.testing.assert_close(values[key], tensor, rtol=0, atol=0, msg=f"{shape} shifted={shifted} {key}")

    # Distinct joint rows make a misplaced frame or incorrectly pooled text token observable.
    attended = torch.arange(len(route), dtype=torch.float64)
    vid, txt = unconcat(attended)
    dest = values["restore"]
    assert torch.equal(dest.sort().values, torch.arange(len(route)))
    assert torch.equal(dest[route >= 0], gather)
    copies = dest[route < 0].reshape(len(shapes), TEXT)
    assert torch.equal(copies, rows + torch.arange(TEXT)[None] * len(shapes) + torch.arange(len(shapes))[:, None])
    restored = torch.empty_like(attended).scatter_(0, dest, attended)
    assert torch.equal(restored[:rows], reverse(vid))
    assert torch.equal(restored[rows:].reshape(TEXT, len(shapes)).mean(1), txt)
    if projection is not None:
        packed = projection[values["rows"]]
        assert torch.equal(packed, pack(projection))
        visual = route >= 0
        joint_visual = concat(pack(projection), projection.new_zeros(TEXT, projection.size(1)))[visual]
        raster_output = torch.empty_like(projection)
        raster_output[dest[visual]] = packed[values["joint"][visual]]
        assert torch.equal(packed[values["joint"][visual]], joint_visual)
        assert torch.equal(raster_output, projection)
        print(f"Recovered all {projection.numel()} BF16 projection values, joint offsets {offsets.tolist()}")
    assert subprocess.run([*cmd, str(len(route) - 1)], check=False).returncode == 2
    print(f"{shape} shifted={shifted}: {len(shapes)} windows, {rows} visual / {len(route)} joint rows, "
          f"longest segment {int(values['max_seqlen'][0])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pinned_checkout", type=Path)
    parser.add_argument("--projection", type=Path, help="063e447f seven-frame fixture's projected.bf16")
    args = parser.parse_args()
    projection = None
    if args.projection:
        projection = torch.frombuffer(bytearray(args.projection.read_bytes()), dtype=torch.bfloat16).reshape(6, 2560)
    ref = reference(args.pinned_checkout)
    repo = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory() as temp:
        executable = build(repo, Path(temp))
        for shape in ((3, 1, 2), (9, 19, 29), (33, 1, 2), (1, 19, 29), (1, 30, 40), (1, 3, 5)):
            for shifted in (False, True):
                check(executable, ref, shape, shifted, projection if shape == (3, 1, 2) else None)
        for shape in ((0, 1, 2), (2**31 - 1,) * 3, (2**31 - 1, 1, 1), (1, 150, 1), (1, 1, 20000)):
            assert subprocess.run([executable, *map(str, shape), "0", str(2**31 - 1)], check=False).returncode == 2
    print("Pinned partition, inverse scatter, joint lengths, text pooling and window-local positions matched exactly.")
    print(f"All six single-frame layouts also matched the native still path at {STILL[:8]}.")


if __name__ == "__main__":
    main()
