// SPDX-License-Identifier: Apache-2.0
#include "vae_blocks.h"
#include <arch/rad_vae2d.h>

// Embed the standalone projection graph. Only the composed architecture registers an ABI entry point.
#pragma push_macro("RAD_ARCH_PLUGIN")
#undef RAD_ARCH_PLUGIN
#define RAD_ARCH_PLUGIN(...)
#include "patch_input.cpp"
#pragma pop_macro("RAD_ARCH_PLUGIN")

namespace seedvr2_vae_encoder {
using namespace seedvr2_vae;

struct Bottleneck {
    Residual first, second;
    Vae attention;
    rad_buf bounds, attended, encoded;
    int32_t host_bounds[2];
    bool conditioned;
    Layer moments;
    rad_weight factor;
    rad_op scale;
};
static Bottleneck tails[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    RAD_ARCH_TRY(seedvr2_patch_input::declare(b, meta, ctx));
    RAD_ARCH_TRY(declare_blocks(b, meta, ctx, 4));
    const int slot = rad_build_slot(ctx);
    const auto& e = encoders[slot];
    const auto& last = e.levels[3];
    auto& tail = tails[slot];
    tail.conditioned = false;
    const int64_t rows = seedvr2_vae_stem::stems[slot].capacity / 64;
    constexpr int ch = widths[3];
    rad_buf input = last.output;
    RAD_ARCH_TRY(declare_residual(b, tail.first, "vae.encoder.mid_block.resnets.0",
                                  ch, ch, rows, e.stats, last.grid, input));

    Names names;
    auto& a = tail.attention;
    a = Vae{};
    a.b = b;
    a.nm = &names;
    a.scope = "vae.encoder.mid_block";
    a.base_px = rows;
    a.first_group = grp_model().layer;
    tail.bounds = decl_b(b, names.f("%s.frame_bounds", a.scope), RAD_I32, {2}, RAD_BUF_PERSIST);
    if (!tail.bounds) return RAD_E_INVAL;
    tail.attended = a.attention_gn({input, ch, 0}, "vae.encoder.mid_block.attentions.0", groups, 1e-6).buf;
    for (const auto& op : a.ops)
        if (!op.op || !op.y.buf || ((op.kind == VOp::LIN || op.kind == VOp::GNORM) && (!op.w || !op.b)))
            return RAD_E_INVAL;
    if (!a.gn_stats) return RAD_E_INVAL;
    RAD_ARCH_TRY(a.attn_reads(tail.bounds));
    a.nm = nullptr;
    a.b = nullptr;

    input = tail.attended;
    RAD_ARCH_TRY(declare_residual(b, tail.second, "vae.encoder.mid_block.resnets.1",
                                  ch, ch, rows, e.stats, last.grid, input));
    RAD_ARCH_TRY(declare_layer(b, tail.moments, names, "vae.encoder.conv_norm_out", "vae.encoder.conv_out",
                               "vae.encoder.final_act", "vae.encoder.moments", ch, 32, rows,
                               e.stats, last.grid, input));
    tail.encoded = seedvr2_patch_input::models[slot].encoded;
    tail.factor = weight(b, "vae.scaling_factor", {1}, RAD_F32);
    if (!tail.encoded || !tail.factor) return RAD_E_INVAL;
    tail.scale = rw(b, RAD_OP(b, "scale", RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", 16),
                    RAD_STR("dtype", "bf16")), RAD_WEIGHTS(tail.factor)), {tail.moments.output}, {tail.encoded});
    return tail.scale ? RAD_OK : RAD_E_NOKERNEL;
}

static void step(RadCtx* c, const RadBatch* batch) {
    const int slot = rad_slot(c);
    auto& tail = tails[slot];
    if (batch->gen == RAD_GEN_PASS_DENOISE) {
        const auto* tile = batch->gen_b;
        const auto& stem = seedvr2_vae_stem::stems[slot];
        if (!tail.conditioned || !tile || tile->dec_height != stem.shape[1] || tile->dec_width != stem.shape[2]) {
            rad_step_fail(c, "SeedVR2 input projection requires a matching encoded tile");
            return;
        }
        seedvr2_patch_input::step(c, batch);
        return;
    }
    tail.conditioned = false;
    if (issue_blocks(c, batch, 4) < 0) return;
    const auto& e = encoders[slot];
    const auto& last = e.levels[3];
    const int h = last.shape[1], w = last.shape[2], rows = h * w;
    rad_buf input = last.output;
    if (issue_residual(c, tail.first, e.stats, last.grid, rows, input) < 0) return;
    tail.host_bounds[0] = 0;
    tail.host_bounds[1] = rows;
    if (rad_memcpy_async(rad_buf_ptr(c, tail.bounds), tail.host_bounds, sizeof(tail.host_bounds), rad_stream(c)) < 0) {
        rad_step_fail(c, "SeedVR2 VAE attention frame bounds upload failed");
        return;
    }
    tail.attention.issue(c, h, w, RAD_B(tail.bounds), nullptr);
    input = tail.attended;
    if (issue_residual(c, tail.second, e.stats, last.grid, rows, input) < 0) return;
    if (issue_layer(c, tail.moments, e.stats, last.grid, rows, input) < 0) return;
    // The deterministic posterior mode is the first half of [mean | log variance].
    tail.conditioned = RAD_ISSUE_N(c, tail.scale, rows, bcol(tail.moments.output, 0, 16, rows),
                                   RAD_W(tail.factor), brows(tail.encoded, rows)) >= 0;
}
} // namespace seedvr2_vae_encoder
RAD_ARCH_PLUGIN(seedvr2_vae_encoder, "seedvr2_vae_encoder", "", "0.1", "SeedVR2 s8 still encoder and 3B input projection")
