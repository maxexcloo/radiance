"""Compare the native block-zero feedforward residual to separate PyTorch SwiGLU projections."""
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


def modulate(x, scale, shift):
    norm = x / torch.sqrt(x.square().mean(-1, keepdim=True) + 1e-5)
    return norm * scale + shift


def project_inputs(x, weights, dtype):
    return [F.linear(x.to(dtype), weight.to(dtype)).bfloat16() for weight in weights]


def check(source, time_source, post_attention, reference_post_attention, weights, library, trace, plugin, product_output, block_output):
    assert hashlib.sha256(post_attention.read_bytes()).hexdigest() == "cdcb33780a26e8e95a4a14ccc83898095b3d3800114cf051a118d47b2f3fdd18"
    streams, learned = load_file(post_attention), load_file(source)
    reference_streams = load_file(reference_post_attention)
    time = reference_timestep(load_file(time_source))
    rows, capacity = 58, 59
    ops = ["pixel_norm", "mul_weight", "table_add", "gemm_nt", "act_mul", "gemm_nt", "mul_weight", "add"]
    lines = subprocess.check_output([trace, plugin, "--denoise", str(capacity), str(rows), "32", "464"],
                                    text=True).splitlines()
    ids = [line.split("\t")[1] for line in lines if line.startswith("op\t")]
    limits = dict(zip(ids, [(rows, capacity)] * len(ops) + [(rows, rows)] * len(ops), strict=True))
    inputs = {"dit.block0." + key: value for key, value in streams.items()}
    names, issued = replay_ops(lines, c.CDLL(str(library.resolve())), load_file(weights), inputs, limits)
    assert issued == ops * 2
    products, outputs = {}, {}
    for branch in ("vid", "txt"):
        prefix = f"dit.block0.{branch}.mlp"
        hidden = streams[branch + ".post_attention"]
        scale = time[4::6] + learned[f"blocks.0.ada.{branch}.mlp_scale"].bfloat16()
        shift = time[3::6] + learned[f"blocks.0.ada.{branch}.mlp_shift"].bfloat16()
        modulated = modulate(hidden, scale, shift)
        assert torch.equal(names[prefix + ".modulated"][:rows].view(torch.int16), modulated.view(torch.int16))
        assert torch.equal(names[f"dit.block0.{branch}.post_attention"][:rows].view(torch.int16), hidden.view(torch.int16))
        gate, up = names[prefix + ".gate_up"][:rows].chunk(2, dim=-1)
        product = names[prefix + ".product"][:rows]
        assert torch.equal(product.view(torch.int16), (F.silu(gate) * up).view(torch.int16))
        down = learned[f"blocks.0.mlp.{branch}.proj_out.weight"].bfloat16()
        residual_gate = time[5::6] + learned[f"blocks.0.ada.{branch}.mlp_gate"].bfloat16()
        projected = names[prefix + ".projected"][:rows]
        updated = names[f"dit.block0.{branch}.output"][:rows]
        assert torch.equal(updated.view(torch.int16), (projected * residual_gate + hidden).view(torch.int16))
        input_weights = [learned[f"blocks.0.mlp.{branch}.{proj}.weight"] for proj in ("proj_in_gate", "proj_in")]

        for label, dtype in (("BF16", torch.bfloat16), ("FP32", torch.float32)):
            ref_gate, ref_up = project_inputs(modulated, input_weights, dtype)
            reference = F.silu(ref_gate) * ref_up
            delta = (reference.float() - product.float()).abs()
            print(f"{branch}/{label}: gate {int((gate == ref_gate).sum())}, up {int((up == ref_up).sum())}, "
                  f"product {int((product == reference).sum())}/{product.numel()} exact, max product error {float(delta.max()):.6g}.")
            seeded_down = F.linear(product.to(dtype), down.to(dtype)).bfloat16()
            ref_output = F.linear(reference.to(dtype), down.to(dtype)).bfloat16() * residual_gate + hidden
            difference = (updated.float() - ref_output.float()).abs()
            print(f"{branch}/{label}: seeded down {int((projected == seeded_down).sum())}/{projected.numel()} exact, "
                  f"block output {int((updated == ref_output).sum())}/{updated.numel()} exact, max error {float(difference.max()):.6g}.")
            assert (updated != ref_output).sum() <= updated.numel() // 1000
            far = (projected != seeded_down) & (torch.nextafter(seeded_down, projected) != projected)
            # The 6912-term FP32 reduction can cancel near zero. Compare those lanes in absolute units.
            assert torch.all((projected[far].float() - seeded_down[far].float()).abs() <= 2**-21)
            assert difference.max() <= 0.03125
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
        skip = reference_streams[branch + ".post_attention"]
        raw_gate, raw_up = project_inputs(modulate(skip, scale, shift), input_weights, torch.bfloat16)
        full_ref = F.linear(F.silu(raw_gate) * raw_up, down) * residual_gate + skip
        err = (full_ref.float() - updated.float()).abs()
        print(f"{branch}/BF16 attention through block output: {int((full_ref == updated).sum())}/{updated.numel()} "
              f"exact, max error {float(err.max()):.6g}.")
        assert (full_ref != updated).sum() <= updated.numel() // 1000
        assert err.max() <= 0.03125
        products[branch + ".mlp.product"] = product
        outputs[branch + ".hidden"] = updated
    assert not names["dit.block0.vid.mlp.product"][rows:].count_nonzero()
    assert not names["dit.block0.vid.output"][rows:].count_nonzero()
    for path, tensors in ((product_output, products), (block_output, outputs)):
        with path.open("xb") as file:
            file.write(save(tensors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "time_source", "post_attention", "reference_post_attention", "weights", "library", "trace", "plugin", "product_output", "block_output"):
        parser.add_argument(name, type=Path)
    check(**vars(parser.parse_args()))
