"""Replay the isolated block-zero graph on the pinned fixed text and a 2×29 visual patch grid."""
import argparse
import ctypes as c
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save

from prototype.seedvr2.check_patch_input import replay, replay_ops
from prototype.seedvr2.prepare_patch_input import convert as convert_patch


def reference_timestep(source):
    def linear(x, name):
        return F.linear(x, source[name + ".weight"].bfloat16(), source[name + ".bias"].bfloat16())

    phases = (torch.arange(128).float() * (-math.log(10000) / 128)).exp() * 1000
    time = torch.stack((phases.sin(), phases.cos())).reshape(1, 256).bfloat16()
    for layer in ("emb_in.proj_in", "emb_in.proj_hid"):
        time = F.silu(linear(time, layer))
    return linear(time, "emb_in.proj_out").flatten()


def check(directory, shard, libref, trace, plugin, patch_plugin, rotary_fixture, full_qkv=None, residual_fixture=None):
    source = load_file(directory / "source.safetensors")
    text = torch.load(directory / "pos_emb.pt", map_location="cpu", weights_only=True)
    weights = load_file(shard)
    rows = 58

    def linear(x, name):
        return F.linear(x, source[name + ".weight"].to(x.dtype), source[name + ".bias"].to(x.dtype))

    # Independent THWC conditioning and [dy,dx,c] patch projection up to the existing ABI boundary.
    generator = torch.Generator().manual_seed(2026)
    noise, lq = torch.randn(2, 1, 4, 58, 16, generator=generator, dtype=torch.bfloat16)
    encoded = 0.9152 * lq
    voxels = torch.cat((noise, encoded, torch.ones_like(lq[..., :1])), dim=-1)
    patches = voxels.view(2, 2, 29, 2, 33).permute(0, 2, 1, 3, 4).reshape(rows, 132)
    library = c.CDLL(str(libref.resolve()))
    with TemporaryDirectory() as scratch:
        patch_shard = Path(scratch) / "patch.safetensors"
        convert_patch(directory / "source.safetensors", patch_shard)
        _, visual = replay(trace, patch_plugin, library, load_file(patch_shard), noise, encoded)
    projected = linear(patches.float(), "vid_in.proj").bfloat16()
    assert torch.all((visual == projected) | (torch.nextafter(projected, visual) == visual))
    print(f"Native patch projection supplied {visual.numel()} values. One-step BF16 differences "
          f"from the FP32 reference: {(visual != projected).sum().item()}")
    cmd = [trace, plugin, "--denoise", str(rows), str(rows), "32", "464"]
    lines = subprocess.check_output(cmd, text=True).splitlines()
    branch_ops = ["pixel_norm", "mul_weight", "table_add", "gemm_nt"]
    ops = ["iota", "embed_lookup", *branch_ops, *branch_ops, "gather_rows"]
    names, issued = replay_ops(lines, library, weights, {"dit.hidden": visual},
                               dict.fromkeys(ops, (rows, rows)))
    assert issued == ops

    # The reference computes the phases in FP32, then the MLP in BF16. Interleaving is
    # [attn shift, scale, gate, MLP shift, scale, gate] for each channel.
    time = reference_timestep(source)
    text_hidden = linear(text, "txt_in")
    assert torch.equal(names["dit.txt_hidden"], text_hidden)
    for branch, x in (("vid", visual), ("txt", text_hidden)):
        prefix = f"dit.block0.{branch}"
        scale = source[f"blocks.0.ada.{branch}.attn_scale"].bfloat16() + time[1::6]
        shift = source[f"blocks.0.ada.{branch}.attn_shift"].bfloat16() + time[::6]
        assert torch.equal(weights[prefix + ".scale"], scale)
        assert torch.equal(weights[prefix + ".shift"], shift[None])
        norm = x / torch.sqrt(x.square().mean(-1, keepdim=True) + 1e-5)
        modulated = norm * scale + shift
        assert torch.equal(names[prefix + ".modulated"], modulated)
        qkv = source[f"blocks.0.attn.proj_qkv.{branch}.weight"].bfloat16()
        expected = F.linear(modulated.float(), qkv.float()).bfloat16()
        bf16 = F.linear(modulated, qkv)
        actual = names[prefix + ".qkv"]
        for label, reference in (("FP32", expected), ("BF16", bf16)):
            assert torch.all((actual == reference) | (torch.nextafter(reference, actual) == actual))
            diff = actual.float() - reference.float()
            print(f"{branch} QKV / {label}: {actual.numel() - diff.count_nonzero().item()}/"
                  f"{actual.numel()} exact, max absolute error {diff.abs().max().item():.6g}")
    assert torch.equal(names["dit.block0.window_qkv"], names["dit.block0.vid.qkv"])

    # Capture the inputs before learned per-head Q/K norm and window-local MM-RoPE.
    # At 2×29 patches this still has one regular window and its visual time axis begins at 58.
    selected = torch.tensor([0, 1, 29, 57], dtype=torch.int32)
    rotary = {"frequencies": source["blocks.0.attn.rope.rope.freqs"].bfloat16(),
              "vid.positions": torch.stack((torch.full_like(selected, text.shape[0]), selected // 29, selected % 29)),
              "txt.positions": selected.repeat(3, 1)}
    for branch, name in (("vid", "dit.block0.window_qkv"), ("txt", "dit.block0.txt.qkv")):
        rotary[branch + ".qkv"] = names[name][selected].reshape(-1, 3, 20, 128)
        for component in ("q", "k"):
            key = f"blocks.0.attn.norm_{component}.{branch}.weight"
            rotary[f"{branch}.norm_{component}.weight"] = source[key].bfloat16()

    # A larger ABI trace exercises non-identity window order without a large attention projection.
    cmd[3:] = ["552", "551", "304", "464"]
    records = subprocess.check_output(cmd, text=True).splitlines()
    counts = [int(r.split("\t")[2]) for r in records if r.startswith("issue\t")]
    assert counts == [58, 58] + [551] * 4 + [58] * 4 + [551]
    upload, = (r.split("\t")[2] for r in records if r.startswith("upload\t"))
    index = torch.frombuffer(bytearray.fromhex(upload), dtype=torch.int32)
    grid = torch.arange(551).view(19, 29)
    expected = torch.cat([grid[y, x].flatten() for x in (slice(0, 25), slice(25, 29))
                          for y in (slice(0, 17), slice(17, 19))])
    assert torch.equal(index, expected)
    if residual_fixture is not None:
        assert torch.equal(names["dit.hidden"].view(torch.int16), visual.view(torch.int16))
        with residual_fixture.open("xb") as file:
            file.write(save({"vid.hidden": names["dit.hidden"], "txt.hidden": names["dit.txt_hidden"]}))
    if full_qkv is not None:
        full = {branch + ".qkv": names[name].reshape(rows, 3, 20, 128) for branch, name in
                (("vid", "dit.block0.window_qkv"), ("txt", "dit.block0.txt.qkv"))}
        with full_qkv.open("xb") as file:
            file.write(save(full))
    with rotary_fixture.open("xb") as file:
        file.write(save(rotary))
    print("Block-zero visual rows feed the regular-window gather and text rows remain in token order.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "shard", "libref", "trace", "plugin", "patch_plugin", "rotary_fixture"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--full-qkv", type=Path, help="save all 58 rows per stream for the joint attention fixture")
    parser.add_argument("--residual-fixture", type=Path, help="save original hidden states for the residual additions")
    check(**vars(parser.parse_args()))
