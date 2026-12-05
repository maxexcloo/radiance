// SPDX-License-Identifier: Apache-2.0
#include "modulated_projection.h"
#include "fixed_positive.h"

namespace seedvr2_block0_input {
using namespace rad::arch;

constexpr int hidden = seedvr2::FixedPositive::hidden, text_rows = seedvr2::FixedPositive::text_rows, patch_pixels = 16;

struct Block {
    rad_buf visual;
    seedvr2::FixedPositive positive;
    seedvr2::WindowQKV qkv;
    seedvr2::StillWindows layout;
};
static Block models[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta*, const RadBuildCtx* ctx) {
    const int slot = rad_build_slot(ctx);
    if (ctx->world_size != 1 || ctx->rank || slot < 0 || slot >= RAD_MAX_SLOTS) return RAD_E_INVAL;
    const int64_t rows = ctx->max_tok;
    if (rows < 1 || rows > INT32_MAX / 4) return RAD_E_SHAPE;
    auto& m = models[slot];
    m.visual = decl_b(b, "dit.hidden", RAD_BF16, {rows, hidden}, RAD_BUF_PERSIST);
    if (!m.visual) return RAD_E_INVAL;
    RAD_ARCH_TRY(m.positive.declare(b));
    seedvr2::BlockWeights vid_weights("dit.block0.vid"), txt_weights("dit.block0.txt");
    return m.qkv.declare(b, "dit.block0", rows, text_rows, m.visual, m.positive.text, vid_weights, txt_weights);
}

static void step(RadCtx* c, const RadBatch* batch) {
    auto& m = models[rad_slot(c)];
    const auto* tile = batch->gen_b;
    const int64_t rows = batch->n_tok;
    if (batch->gen != RAD_GEN_PASS_DENOISE || !tile || rows < 1 || rows > m.qkv.window.capacity ||
        tile->dec_height < 1 || tile->dec_width < 1 || tile->dec_height % patch_pixels ||
        tile->dec_width % patch_pixels ||
        int64_t(tile->dec_height / patch_pixels) * (tile->dec_width / patch_pixels) != rows) {
        rad_step_fail(c, "SeedVR2 block zero requires a matching aligned still tile within capacity");
        return;
    }
    m.layout = seedvr2::still_windows(tile->dec_height / patch_pixels, tile->dec_width / patch_pixels, false);
    if (m.layout.rows.empty()) {
        rad_step_fail(c, "SeedVR2 block zero requires a nonempty window grid");
        return;
    }
    if (m.positive.load(c) < 0) return;
    if (m.qkv.run(c, m.layout, m.visual, m.positive.text, text_rows) < 0) rad_step_fail(c, "SeedVR2 visual QKV partition failed");
}
} // namespace seedvr2_block0_input

RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2_block0_input, "seedvr2_3b_block0_input", "", "0.1", "SeedVR2 3B block zero QKV")
