"""Run the pinned encoder through its first spatial downsampler; keep weights and goldens in the cache directory."""
import ast
import hashlib
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import urllib.request

import torch
from torch import nn
import torch.nn.functional as F

from stage_block import rev, repo

quarter = sys.argv[4:] == ["--quarter"]
directory, vae_path, pipeline_path = map(Path, sys.argv[1:4])
directory.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)


def source(path, digest):
    text = path.read_bytes()
    assert hashlib.sha256(text).hexdigest() == digest
    return ast.parse(text)


def slice_weights(name, start, size, digest):
    path = directory / name
    if not path.exists():
        end = start + size - 1
        url = f"https://huggingface.co/{repo}/resolve/{rev}/vae/diffusion_pytorch_model.safetensors"
        req = urllib.request.Request(f"{url}?range={start}-{end}", headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(req, timeout=30) as response:
            assert response.status == 206 and response.headers["Content-Range"] == f"bytes {start}-{end}/6955556660"
            data = response.read(size)
        assert hashlib.sha256(data).hexdigest() == digest
        path.write_bytes(data)
    data = bytearray(path.read_bytes())
    assert hashlib.sha256(data).hexdigest() == digest
    return torch.frombuffer(data, dtype=torch.float32)


tree = source(vae_path, "981f8dee3d2feb7f12ff95e0de0619849a4cc40caf60cf0bf9f5b02b840f8018")
names = {"Kandinsky6SRSafeConv3d", "Kandinsky6SRCausalConv3d", "Kandinsky6VAERMSNorm",
         "Kandinsky6SRSpatialNorm3D", "Kandinsky6SRResnetBlock3D", "Kandinsky6SRDownsample"}
tree.body = [n for n in tree.body if getattr(n, "name", "") in names or
             (isinstance(n, ast.Assign) and n.targets[0].id == "CONV_CHUNK_ELEMENTS")]
upstream = dict(torch=torch, nn=nn, F=F, math=math)
exec(compile(tree, str(vae_path), "exec"), upstream)
tree = source(pipeline_path, "8f06a45e74c75850c7b801346d07de40f516d0eb9324ebd6072e98e9618172a9")
encode = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "encode_video")
tree.body = [encode]
exec(compile(tree, str(pipeline_path), "exec"), upstream)

stem = upstream["Kandinsky6SRCausalConv3d"](3, 16, 3)
block = upstream["Kandinsky6SRResnetBlock3D"](16, 16)


def load(module, data):
    weights = {}
    for name, tensor in sorted(module.state_dict().items()):
        weights[name] = data[:tensor.numel()].reshape(tensor.shape)
        data = data[tensor.numel():]
    assert data.numel() == 0
    module.load_state_dict(weights)


def write(out, tensor):
    x = tensor.permute(0, 2, 3, 4, 1).contiguous()
    out.write((x.view(torch.uint16) if x.dtype == torch.bfloat16 else x).numpy().tobytes())


level3_spatial = sys.argv[4:] == ["--level3-spatial"]
if sys.argv[4:] == ["--level3"] or level3_spatial:
    block3 = upstream["Kandinsky6SRResnetBlock3D"](512, 512)
    load(block3, slice_weights("kvae-level3-block0.f32", 5913177908, 56631296,
                               "6b7be363358dc0f90b446762ae70340a1eb6d29b7e84486ce624e5f8c4bfd43c"))
    if level3_spatial:
        second3 = upstream["Kandinsky6SRResnetBlock3D"](512, 512)
        load(second3, slice_weights("kvae-level3-block1.f32", 5969809204, 56631296,
                                    "8bd58a814dcd430d8344c447f83caa45c5ac4cc732e28076b6b1faf920bf2f24"))
        down3 = upstream["Kandinsky6SRDownsample"](512, compress_time=False)
        load(down3, slice_weights("kvae-level3-down.f32", 6026440500, 23076864,
                                  "2d2f63f74e2e76f5d86cd5a0d2bb7db9dba911850d3c93aeb8632f2d0847f9b9"))
    trace = Path(os.environ["RAD_KANDINSKY_KVAE_TRACE"])
    oracle = bytearray((directory / "kvae_quarter.bin").read_bytes())
    assert hashlib.sha256(oracle).hexdigest() == "ec0c1142125622cbb1a82cc6e4d7c60f39ce74d895bb15611430bf8bc541a249"
    offset = 21 * 16 * 16 * 3 * 4
    filename = "kvae_level3_spatial.bin" if level3_spatial else "kvae_level3.bin"
    with torch.no_grad(), (directory / filename).open("wb") as out:
        for dtype, digest in ((torch.float32, "ab9171ad8fab4b462f8ba185a5e4f259b7ca3c5297702ddd7a68cc0269ca0061"),
                              (torch.bfloat16, "b51012e431fd6b207e941372b987e0d3be95a9f2f8e1554ef16b038b6bd60302")):
            block3.to(dtype)
            size = dtype.itemsize
            offset += 2 * 11 * 4 * 4 * 256 * size
            count = 6 * 2 * 2 * 512
            upstream_input = torch.frombuffer(oracle, dtype=dtype, count=count, offset=offset)
            offset += count * size
            carried = bytearray((trace / f"{dtype}.down2.native").read_bytes())
            assert hashlib.sha256(carried).hexdigest() == digest
            for values in (upstream_input, torch.frombuffer(carried, dtype=dtype)):
                x = values.reshape(1, 6, 2, 2, 512).permute(0, 4, 1, 2, 3).contiguous()
                cache = block3.make_cache()
                y = torch.cat([block3(chunk, cache) for chunk in x.split((5, 1), dim=2)], 2)
                whole = block3(x, block3.make_cache())
                if dtype == torch.float32:
                    torch.testing.assert_close(y, whole, atol=3e-5, rtol=1e-5)
                else:
                    torch.testing.assert_close(y, whole)
                reset = block3(x[:, :, 5:], block3.make_cache())
                assert (reset.float() - y[:, :, 5:].float()).square().mean().sqrt() > 0.05
                write(out, x)
                write(out, y)
                if level3_spatial:
                    second3.to(dtype)
                    down3.to(dtype)
                    cache = second3.make_cache()
                    chunks = [second3(chunk, cache) for chunk in y.split((5, 1), dim=2)]
                    z = torch.cat(chunks, 2)
                    reduced = torch.cat([down3(chunk, {}) for chunk in chunks], 2)
                    assert reduced.shape == (1, 1024, 6, 1, 1)
                    wrong = down3(z.flip((-1,)), {})
                    assert (reduced.float() - wrong.float()).square().mean().sqrt() > 0.05
                    write(out, z)
                    write(out, reduced)
    assert offset == len(oracle)
    sys.exit(0)


load(stem, slice_weights("kvae-encoder-stem.f32", 5852327220, 5248,
                         "ade1557a965952396fda288ca00de20b658a2b00e44ccee53b776d8b01e60eef"))
load(block, slice_weights("kvae-block0.f32", 5866488756, 55552,
                          "7e0d63d21ba89ae0b01d0f39a9f4503ccd5c153a0fc50f950e284295116bfe05"))
block1 = upstream["Kandinsky6SRResnetBlock3D"](16, 16)
load(block1, slice_weights("kvae-block1.f32", 5866544308, 55552,
                           "66bbae383ec846f7cf8a2a900ada6234ff78dbf714c071c9e8d95c44bc6ebfee"))
down = upstream["Kandinsky6SRDownsample"](16, compress_time=False)
load(down, slice_weights("kvae-down0.f32", 5866599860, 22784,
                         "edfed26a15124e4d99a717c431ffde97998b5f251614af1ba6ba473c93b519a3"))
wide = upstream["Kandinsky6SRResnetBlock3D"](32, 128)
load(wide, slice_weights("kvae-level1-block0.f32", 5866622644, 2230400,
                         "eba52c645f0862a3fbb28a2cd527fcef6b4d7422dc22fdad5d88cf5411262f9f"))
follow = upstream["Kandinsky6SRResnetBlock3D"](128, 128)
load(follow, slice_weights("kvae-level1-block1.f32", 5868853044, 3540992,
                           "1ff743c2593c64e5a63caf8265476e5466afdb01005a296c246e9647c74d142f"))
compress = upstream["Kandinsky6SRDownsample"](128, compress_time=True)
load(compress, slice_weights("kvae-level1-down.f32", 5872394036, 2494464,
                             "706dc744a0da84ba2c3b03be608a344125fe7632557137170f4944ee6c652e8a"))
level2 = upstream["Kandinsky6SRResnetBlock3D"](256, 256)
load(level2, slice_weights("kvae-level2-block0.f32", 5874888500, 14159872,
                           "98ce62771e843038e190692acc04b81266be28caa932dcdfbdb22c6fc1220fb1"))
if quarter:
    last_block = upstream["Kandinsky6SRResnetBlock3D"](256, 256)
    load(last_block, slice_weights("kvae-level2-block1.f32", 5889048372, 14159872,
                                   "8fd7d54ac8e90db58789944415871c67c6909a3d65573d609ecdb558836f5aca"))
    down2 = upstream["Kandinsky6SRDownsample"](256, compress_time=True)
    load(down2, slice_weights("kvae-level2-down.f32", 5903208244, 9969664,
                              "c90a72cf5e74578c208426e0455147e5cf981db06875e815f9cf624dd43b40a9"))
h, w = (16, 16) if quarter else (4, 8)
video = torch.rand(1, 3, 21, h, w, generator=torch.Generator().manual_seed(144)) * 2 - 1


def ordered_conv(x, conv):
    # Same operands and padding as upstream, with the native FP32 reduction order.
    _, _, frames, height, width = x.shape
    weight = conv.weight.float()
    padded = F.pad(torch.cat((x[:, :, :1].expand(-1, -1, 2, -1, -1), x), 2), (1, 1, 1, 1)).float()
    acc = torch.zeros((1, weight.shape[0], frames, height, width), dtype=torch.float32)
    for t in range(3):
        for y in range(3):
            for col in range(3):
                window = padded[:, :, t:t + frames, y:y + height, col:col + width]
                for c in range(weight.shape[1]):
                    acc += window[:, c:c + 1] * weight[:, c, t, y, col, None, None, None]
    return (acc + conv.bias.float()[None, :, None, None, None]).to(x.dtype)


trace = os.environ.get("RAD_KANDINSKY_KVAE_TRACE") if quarter else None
target = Path(trace) if trace else directory
with torch.no_grad(), (target / ("kvae_quarter.bin" if quarter else "kvae_compress.bin")).open("wb") as out:
    write(out, video)
    for dtype in (torch.float32, torch.bfloat16):
        stem.to(dtype)
        block.to(dtype)
        block1.to(dtype)
        down.to(dtype)
        wide.to(dtype)
        follow.to(dtype)
        compress.to(dtype)
        level2.to(dtype)
        # The identity posterior captures exactly the video passed to vae.encode.
        identity = SimpleNamespace(dtype=dtype, config=SimpleNamespace(scaling_factor=1),
                                   encode=lambda x, **kwargs: (SimpleNamespace(mode=lambda: x),))
        x = upstream["encode_video"](SimpleNamespace(vae=identity), video)
        stem_cache, block_cache = stem.make_cache(), block.make_cache()
        carry1 = block1.make_cache()
        carry_wide, carry_follow = wide.make_cache(), follow.make_cache()
        widened, followed = [], []
        stems, outputs, seconds, downs = [], [], [], []
        for segment in x.split([17, 4], dim=2):
            stems.append(stem(segment, stem_cache))
            outputs.append(block(stems[-1], block_cache))
            seconds.append(block1(outputs[-1], carry1))
            downs.append(down(seconds[-1], {}))
            widened.append(wide(downs[-1], carry_wide))
            followed.append(follow(widened[-1], carry_follow))
        joined = torch.cat(stems, dim=2)
        result = torch.cat(outputs, dim=2)
        whole = stem(x, stem.make_cache())
        torch.testing.assert_close(joined, whole)
        torch.testing.assert_close(result, block(whole, block.make_cache()))
        reset = stem(x[:, :, 17:], stem.make_cache())
        reset_error = (reset - stems[-1]).float().square().mean().sqrt().item()
        assert reset_error > 0.05
        # Hold time padding fixed and change only spatial edge padding.
        wrong_edges = F.pad(x[:, :, :1].float(), (1, 1, 1, 1, 0, 0), mode="replicate").to(dtype)
        wrong_edges = stem.conv(wrong_edges.expand(-1, -1, 3, -1, -1))
        edge_error = (wrong_edges - joined[:, :, :1]).float().square().mean().sqrt().item()
        assert edge_error > 0.05
        print(dtype, "reset/edge control RMS", reset_error, edge_error)
        if dtype == torch.float32:
            rounded_fp32 = result.bfloat16()
        else:
            different = (result != rounded_fp32).sum().item()
            assert different > result.numel() // 4
            print("BF16 versus final-only rounding:", different, "/", result.numel())
        second = torch.cat(seconds, dim=2)
        reduced = torch.cat(downs, dim=2)
        torch.testing.assert_close(second, block1(result, block1.make_cache()))
        torch.testing.assert_close(reduced, down(second, {}))
        # Move only the spatial convolution origin from (0,0) to (1,1).
        def shift_phase(module, inputs, _):
            return F.conv3d(F.pad(inputs[0], (0, 1, 0, 1)), module.weight, module.bias, module.stride)
        hook = down.spatial_conv.register_forward_hook(shift_phase)
        shifted = down(second, {})
        hook.remove()
        phase_rms = (shifted.float() - reduced.float()).square().mean().sqrt().item()
        assert phase_rms > 0.05
        print(dtype, "downsample phase control RMS", phase_rms)
        if not quarter:
            write(out, joined)
            write(out, result)
            write(out, second)
            write(out, reduced)
        first_wide = torch.cat(widened, dim=2)
        last = torch.cat(followed, dim=2)
        torch.testing.assert_close(first_wide, wide(reduced, wide.make_cache()))
        torch.testing.assert_close(last, follow(first_wide, follow.make_cache()))
        hook = wide.nin_shortcut.register_forward_hook(lambda module, inputs, output: torch.zeros_like(output))
        without_skip = wide(reduced, wide.make_cache())
        hook.remove()
        skip_rms = (first_wide.float() - without_skip.float()).square().mean().sqrt().item()
        assert skip_rms > 0.05
        print(dtype, "learned skip control RMS", skip_rms)
        if dtype == torch.bfloat16:
            # Same rounded input and weights, with the CPU convolution backend changed.
            with torch.backends.mkldnn.flags(enabled=False):
                alternate = wide(reduced, wide.make_cache())
                alternate_last = follow(alternate, follow.make_cache())
            for default, other in ((first_wide, alternate), (last, alternate_last)):
                delta = default.float() - other.float()
                print("BF16 convolution backend control:", (delta != 0).sum().item(),
                      "different, max", delta.abs().max().item(), "RMS", delta.square().mean().sqrt().item())
        if not quarter:
            write(out, first_wide)
            write(out, last)
        def stream(parts):
            history, block_history = compress.make_cache(), level2.make_cache()
            samples, encoded = [], []
            for piece in last.split(parts, dim=2):
                samples.append(compress(piece, history))
                encoded.append(level2(samples[-1], block_history))
            return samples, torch.cat(encoded, 2)

        samples, encoded = stream([17, 4])
        assert [x.shape[2] for x in samples] == [9, 2]
        compressed = torch.cat(samples, 2)
        assert compressed.shape == (1, 256, 11, h // 4, w // 4)
        for parts in ([21], [1, 16, 4]):
            other, result = stream(parts)
            torch.testing.assert_close(compressed, torch.cat(other, 2))
            torch.testing.assert_close(encoded, result)

        # Keep the stride-two phase but erase the stride-one filter's incoming frame.
        history = compress.make_cache()
        compress(last[:, :, :17], history)
        history["temporal_conv"][0]["padding"].zero_()
        wrong_carry = compress(last[:, :, 17:], history)
        carry_rms = (samples[-1].float() - wrong_carry.float()).square().mean().sqrt().item()
        # Change only the temporal origin by one input frame and keep eleven output frames.
        shifted = compress(torch.cat((last[:, :, :1], last[:, :, :-1]), dim=2), compress.make_cache())
        time_rms = (compressed.float() - shifted.float()).square().mean().sqrt().item()
        assert min(time_rms, carry_rms) > 0.001
        print(dtype, "temporal phase/carry control RMS", time_rms, carry_rms)
        if not quarter:
            write(out, compressed)
        write(out, encoded)
        if quarter:
            last_block.to(dtype)
            down2.to(dtype)
            full_block = last_block(encoded, last_block.make_cache())
            full_output = down2(full_block, down2.make_cache())
            assert full_output.shape == (1, 512, 6, h // 8, w // 8)
            if trace:
                # Replay each trained module on the *native* preceding activation,
                # using the original 17+4 split (9+2 after time compression).
                previous = x
                for name, module, reference in (
                    ("stem", stem, joined), ("res0", block, torch.cat(outputs, 2)),
                    ("res1", block1, second), ("down0", down, reduced), ("wide", wide, first_wide),
                    ("follow", follow, last), ("down1", compress, compressed), ("res2", level2, encoded),
                    ("res3", last_block, full_block), ("down2", down2, full_output),
                ):
                    path = Path(trace) / f"{dtype}.{name}.native"
                    assert path.stat().st_size == reference.numel() * reference.element_size()
                    native = torch.from_file(str(path), size=reference.numel(), dtype=dtype)
                    native = native.reshape(reference.permute(0, 2, 3, 4, 1).shape).permute(0, 4, 1, 2, 3)
                    cache = module.make_cache()
                    parts = (17, 4) if previous.shape[2] == 21 else (9, 2)
                    same = torch.cat([module(chunk, cache) for chunk in previous.split(parts, dim=2)], 2)
                    for comparison, other in (("chain", reference), ("same", same)):
                        delta = native.float() - other.float()
                        relative = delta.norm() / other.float().norm()
                        print(dtype, name, comparison, "differ", delta.count_nonzero().item(),
                              "max", delta.abs().max().item(), "relative RMS", relative.item())
                    if name == "stem":
                        # Same rounded operands and causal geometry, accumulated in FP64.
                        padded = F.pad(torch.cat((x[:, :, :1].expand(-1, -1, 2, -1, -1), x), 2),
                                       (1, 1, 1, 1))
                        ordered = ordered_conv(x, stem.conv)
                        assert torch.equal(native, ordered)
                        precise = F.conv3d(padded.double(), stem.conv.weight.double(),
                                           stem.conv.bias.double()).to(dtype)
                        for label, value in (("native", native), ("upstream", reference)):
                            error = value.float() - precise.float()
                            print(dtype, name, label, "vs rounded FP64", error.count_nonzero().item(),
                                  "max", error.abs().max().item())
                    if name == "res0" and dtype == torch.bfloat16:
                        branch = ordered_conv(F.silu(block.norm1(previous)), block.conv1.conv)
                        branch = ordered_conv(F.silu(block.norm2(branch)), block.conv2.conv)
                        assert torch.equal(native, branch + previous)
                    previous = native.contiguous()
            for parts, counts in (([9, 2], [5, 1]), ([1, 8, 2], [1, 4, 1])):
                bc, dc = last_block.make_cache(), down2.make_cache()
                blocks, outputs = [], []
                for part in encoded.split(parts, dim=2):
                    blocks.append(last_block(part, bc))
                    outputs.append(down2(blocks[-1], dc))
                assert [x.shape[2] for x in outputs] == counts
                torch.testing.assert_close(full_block, torch.cat(blocks, 2))
                torch.testing.assert_close(full_output, torch.cat(outputs, 2), **({"atol": 3e-5, "rtol": 1e-5} if dtype == torch.float32 else {}))
            dc = down2.make_cache()
            down2(full_block[:, :, :9], dc)
            dc["temporal_conv"][0]["padding"].zero_()
            broken = down2(full_block[:, :, 9:], dc)
            carry = (broken.float() - full_output[:, :, -1:].float()).square().mean().sqrt().item()
            shifted = down2(torch.cat((full_block[:, :, :1], full_block[:, :, :-1]), 2), down2.make_cache())
            phase = (shifted.float() - full_output.float()).square().mean().sqrt().item()
            assert min(carry, phase) > 0.001
            print(dtype, "second temporal phase/carry control RMS", phase, carry)
            write(out, full_block)
            write(out, full_output)
