"""Compare the native block-zero feedforward expansion to separate PyTorch SwiGLU projections."""
import argparse
import ctypes as c
import hashlib
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save

from prototype.seedvr2.check_block0_input import reference_timestep
from prototype.seedvr2.check_patch_input import replay_ops


def check(source, time_source, post_attention, weights, library, trace, plugin, output):
    assert hashlib.sha256(post_attention.read_bytes()).hexdigest() == "cdcb33780a26e8e95a4a14ccc83898095b3d3800114cf051a118d47b2f3fdd18"
    streams, learned = load_file(post_attention), load_file(source)
    time = reference_timestep(load_file(time_source))
    rows, capacity = 58, 59
    ops = ["pixel_norm", "mul_weight", "table_add", "gemm_nt", "act_mul"]
    lines = subprocess.check_output([trace, plugin, "--denoise", str(capacity), str(rows), "32", "464"],
                                    text=True).splitlines()
    ids = [line.split("\t")[1] for line in lines if line.startswith("op\t")]
    limits = dict(zip(ids, [(rows, capacity)] * len(ops) + [(rows, rows)] * len(ops), strict=True))
    inputs = {"dit.block0." + key: value for key, value in streams.items()}
    names, issued = replay_ops(lines, c.CDLL(str(library.resolve())), load_file(weights), inputs, limits)
    assert issued == ops * 2
    result = {}
    for branch in ("vid", "txt"):
        prefix = f"dit.block0.{branch}.mlp"
        hidden = streams[branch + ".post_attention"]
        norm = hidden / torch.sqrt(hidden.square().mean(-1, keepdim=True) + 1e-5)
        scale = time[4::6] + learned[f"blocks.0.ada.{branch}.mlp_scale"].bfloat16()
        shift = time[3::6] + learned[f"blocks.0.ada.{branch}.mlp_shift"].bfloat16()
        modulated = norm * scale + shift
        assert torch.equal(names[prefix + ".modulated"][:rows].view(torch.int16), modulated.view(torch.int16))
        assert torch.equal(names[f"dit.block0.{branch}.post_attention"][:rows].view(torch.int16), hidden.view(torch.int16))
        gate, up = names[prefix + ".gate_up"][:rows].chunk(2, dim=-1)
        product = names[prefix + ".product"][:rows]
        assert torch.equal(product.view(torch.int16), (F.silu(gate) * up).view(torch.int16))
        for label, dtype in (("BF16", torch.bfloat16), ("FP32", torch.float32)):
            ref_gate, ref_up = (F.linear(modulated.to(dtype), learned[f"blocks.0.mlp.{branch}.{proj}.weight"].to(dtype)).bfloat16()
                                for proj in ("proj_in_gate", "proj_in"))
            reference = F.silu(ref_gate) * ref_up
            delta = (reference.float() - product.float()).abs()
            print(f"{branch}/{label}: gate {int((gate == ref_gate).sum())}, up {int((up == ref_up).sum())}, "
                  f"product {int((product == reference).sum())}/{product.numel()} exact, max product error {float(delta.max()):.6g}.")
            for actual, expected in ((gate, ref_gate), (up, ref_up)):
                assert torch.all((actual == expected) | (torch.nextafter(expected, actual) == actual))
            # Bound the rounded product of the neighbouring BF16 projection values, including
            # the nonmonotone branch of SiLU near its minimum.
            def neighbours(x):
                return (torch.nextafter(x, torch.full_like(x, -torch.inf)), x,
                        torch.nextafter(x, torch.full_like(x, torch.inf)))

            candidates = torch.stack([F.silu(g) * u for g in neighbours(ref_gate) for u in neighbours(ref_up)])
            assert torch.all((product >= candidates.amin(0)) & (product <= candidates.amax(0)))
            assert (product != reference).sum() <= product.numel() // 1000
        result[branch + ".mlp.product"] = product
    assert not names["dit.block0.vid.mlp.product"][rows:].count_nonzero()
    with output.open("xb") as file:
        file.write(save(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "time_source", "post_attention", "weights", "library", "trace", "plugin", "output"):
        parser.add_argument(name, type=Path)
    check(**vars(parser.parse_args()))
