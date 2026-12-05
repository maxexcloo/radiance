"""Replay the native attention projections, AdaSingle gates and residual updates at t=1000."""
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


def check(source, time_source, attention_dir, weights, library, trace, plugin, output, reference_output=None):
    for name, digest in (
        ("attention", "cdcfd541f3c6a22573d3582f6326b625071c1625c562c1bd70ac743b8bdaf357"),
        ("residual", "931ba754834da692396e2eb57b98da8cbd35940b4fab82bc002ec1a71b28ec06"),
    ):
        assert hashlib.sha256((attention_dir / f"{name}.safetensors").read_bytes()).hexdigest() == digest
    attention = load_file(attention_dir / "attention.safetensors")
    residual = load_file(attention_dir / "residual.safetensors")
    original = load_file(source)
    gate_time = reference_timestep(load_file(time_source))[2::6]
    converted = load_file(weights)
    kernel = c.CDLL(str(library.resolve()))
    inputs = {"dit.block0.restored": attention["vid.attended"].reshape(-1, 2560),
              "dit.block0.pooled_text": attention["txt.attended"].reshape(-1, 2560),
              "dit.hidden": residual["vid.hidden"], "dit.txt_hidden": residual["txt.hidden"]}
    cases, references = {}, {}
    for rows in (58, 1):
        capacity = rows + 1
        lines = subprocess.check_output([trace, plugin, "--denoise", str(capacity), str(rows), "32", "464"],
                                        text=True).splitlines()
        ids = [line.split("\t")[1] for line in lines if line.startswith("op\t")]
        limits = dict(zip(ids, [(rows, capacity)] * 3 + [(58, 58)] * 3, strict=True))
        active = {name: x[:rows] if name in ("dit.block0.restored", "dit.hidden") else x for name, x in inputs.items()}
        names, issued = replay_ops(lines, kernel, converted, active, limits)
        assert issued == ["gemm_nt_bias", "mul_weight", "add"] * 2
        for name, x in active.items():
            assert torch.equal(names[name][:len(x)].view(torch.int16), x.view(torch.int16))
        for branch, n in (("vid", rows), ("txt", 58)):
            prefix = "dit.block0." + branch
            x = attention[branch + ".attended"][:n].reshape(n, 2560)
            skip = residual[branch + ".hidden"][:n]
            w = original[f"blocks.0.attn.proj_out.{branch}.weight"].bfloat16()
            bias = original[f"blocks.0.attn.proj_out.{branch}.bias"].bfloat16()
            gate = gate_time + original[f"blocks.0.ada.{branch}.attn_gate"].bfloat16()
            assert torch.equal(converted[prefix + ".attn_gate"], gate)
            projected = names[prefix + ".projected"][:n]
            updated = names[prefix + ".post_attention"][:n]
            torch.testing.assert_close(updated.view(torch.int16), (projected * gate + skip).view(torch.int16), atol=0, rtol=0)
            if rows == 1:
                assert torch.equal(updated, cases[branch + ".post_attention"][:n])
                continue
            for label, expected in (("BF16", F.linear(x, w, bias)),
                                    ("FP32", F.linear(x.float(), w.float(), bias.float()).bfloat16())):
                ref = expected * gate + skip
                if label == "BF16":
                    references[branch + ".post_attention"] = ref
                diff = (updated.float() - ref.float()).abs()
                print(f"{branch}/{label}: projection {int((projected == expected).sum())}/{projected.numel()} exact, "
                      f"residual {int((updated == ref).sum())}/{updated.numel()} exact, max error {float(diff.max()):.6g}.")
                assert torch.all((projected == expected) | (torch.nextafter(expected, projected) == projected))
                # Bracket the BF16 residual by projecting one neighbouring BF16 value in each direction.
                lo = torch.nextafter(expected, torch.full_like(expected, -torch.inf)) * gate + skip
                hi = torch.nextafter(expected, torch.full_like(expected, torch.inf)) * gate + skip
                assert torch.all((updated >= torch.minimum(lo, hi)) & (updated <= torch.maximum(lo, hi)))
            cases[branch + ".post_attention"] = updated
        assert not names["dit.block0.vid.post_attention"][rows:].count_nonzero()
    with output.open("xb") as file:
        file.write(save(cases))
    if reference_output:
        with reference_output.open("xb") as file:
            file.write(save(references))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "time_source", "attention_dir", "weights", "library", "trace", "plugin", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--reference-output", type=Path)
    check(**vars(parser.parse_args()))
