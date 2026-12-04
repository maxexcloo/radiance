// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "vae_residual.h"
#include <arch/rad_vae2d.h>

namespace seedvr2_vae {
struct FrameAttention {
    Vae graph;
    rad_buf bounds, output;
    int32_t host_bounds[2];
};

static int declare_attention(RadBuilder* b, FrameAttention& frame, const char* scope, int channels,
                             int64_t rows, rad_buf& input) {
    Names names;
    auto& a = frame.graph;
    a = Vae{};
    a.b = b;
    a.nm = &names;
    a.scope = scope;
    a.base_px = rows;
    a.first_group = grp_model().layer;
    frame.bounds = decl_b(b, names.f("%s.frame_bounds", a.scope), RAD_I32, {2}, RAD_BUF_PERSIST);
    if (!frame.bounds) return RAD_E_INVAL;
    input = a.attention_gn({input, channels, 0}, names.f("%s.attentions.0", scope), groups, 1e-6).buf;
    for (const auto& op : a.ops)
        if (!op.op || !op.y.buf || ((op.kind == VOp::LIN || op.kind == VOp::GNORM) && (!op.w || !op.b)))
            return RAD_E_INVAL;
    if (!a.gn_stats) return RAD_E_INVAL;
    RAD_ARCH_TRY(a.attn_reads(frame.bounds));
    a.nm = nullptr;
    a.b = nullptr;

    frame.output = input;
    return RAD_OK;
}

static int issue_attention(RadCtx* c, FrameAttention& frame, int h, int w, rad_buf& input) {
    const int rows = h * w;
    frame.host_bounds[0] = 0;
    frame.host_bounds[1] = rows;
    if (rad_memcpy_async(rad_buf_ptr(c, frame.bounds), frame.host_bounds, sizeof(frame.host_bounds), rad_stream(c)) < 0) {
        return rad_step_fail(c, "SeedVR2 VAE attention frame bounds upload failed");
    }
    frame.graph.issue(c, h, w, RAD_B(frame.bounds), nullptr);
    input = frame.output;
    return RAD_OK;
}
} // namespace seedvr2_vae
