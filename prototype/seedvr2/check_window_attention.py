"""Compare the native joint attention and output layout with the pinned runner's per-window SDPA."""
from itertools import pairwise

import torch
import torch.nn.functional as F


def attend_window(qkv, high_precision):
    q, k, v = qkv.permute(1, 2, 0, 3).unbind(0)
    if high_precision:
        scores = q.double() @ k.double().transpose(-1, -2) / q.shape[-1]**0.5
        return (scores.softmax(-1) @ v.double()).transpose(0, 1).bfloat16()
    return F.scaled_dot_product_attention(q[None], k[None], v[None], dropout_p=0.0,
                                          is_causal=False)[0].transpose(0, 1)


def check_outputs(qkv, cu, names, visual_order, visual_lengths, prefix="dit.block0", roundoff=2e-6):
    joint, _, heads, lanes = qkv.shape
    rows, windows = len(visual_order), len(visual_lengths)
    actual = names[prefix + ".attended"][:joint].view(joint, heads, lanes)
    assert cu.dtype == torch.int32 and cu.ndim == 1
    high, cpu = [], []
    for begin, end in pairwise(cu.tolist()):
        high.append(attend_window(qkv[begin:end], True))
        cpu.append(attend_window(qkv[begin:end], False))
    exact = torch.cat(high)
    bf16 = torch.cat(cpu)
    error = (actual.float() - exact.float()).abs()
    adjacent = (actual == exact) | (torch.nextafter(exact, actual) == actual)
    cpu_error = actual.float() - bf16.float()
    cpu_rel = torch.linalg.vector_norm(cpu_error) / torch.linalg.vector_norm(bf16.float())
    print(f"Attention {joint} rows: {int((actual == exact).sum())}/{actual.numel()} exact vs rounded FP64, "
          f"largest absolute error {float(error.max()):.6g}, largest beyond one BF16 step "
          f"{float(error.masked_fill(adjacent, 0).max()):.6g}. CPU BF16 SDPA has "
          f"{int((actual == bf16).sum())} exact, max {float(cpu_error.abs().max()):.6g}, "
          f"relative L2 {float(cpu_rel):.6g}.")
    # FP32 dot products and value sums can cross a BF16 midpoint. Cancellation near zero
    # makes a small absolute difference span multiple BF16 values.
    assert torch.all(adjacent | (error <= roundoff))
    assert (actual != exact).sum() <= actual.numel() // 1000
    torch.testing.assert_close(actual.float(), bf16.float(), rtol=0.012, atol=0.01)
    assert cpu_rel < 0.004

    # Pinned repeat_concat_idx.unconcat_coalesce sorts the original visual/text token ids,
    # averages copies of each text token, then window_reverse restores the visual raster.
    text = (joint - rows) // windows
    txt_ids = rows + torch.arange(text)
    tgt_ids = torch.cat([x for vid_ids in torch.arange(rows).split(visual_lengths) for x in (vid_ids, txt_ids)])
    vid, txt = actual[tgt_ids.argsort()].split((rows, windows * text))
    expected_vid = vid[visual_order.argsort()]
    expected_txt = txt.reshape(text, windows, heads, lanes).mean(1)
    restored = names[prefix + ".restored"][:rows].view_as(expected_vid)
    pooled = names[prefix + ".pooled_text"].view_as(expected_txt)
    assert torch.equal(restored.view(torch.int16), expected_vid.view(torch.int16))
    assert torch.equal(pooled.view(torch.int16), expected_txt.view(torch.int16))
    assert not names[prefix + ".attended"][joint:].count_nonzero()
    assert not names[prefix + ".restored"][joint:].count_nonzero()
    return {"vid.attended": restored, "txt.attended": pooled}
