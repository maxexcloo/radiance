// SPDX-License-Identifier: Apache-2.0
#include "modulated_projection.h"

namespace seedvr2_block0_input {
using namespace rad::arch;

constexpr int hidden = seedvr2::WindowAttentionRows::hidden, text_rows = 58, patch_pixels = 16;

struct Block {
    rad_buf visual, text, ids;
    rad_weight positive;
    rad_op iota, lookup;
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
    m.text = decl_b(b, "dit.txt_hidden", RAD_BF16, {text_rows, hidden}, RAD_BUF_PERSIST);
    m.ids = decl_b(b, "dit.text_ids", RAD_I32, {text_rows});
    m.positive = seedvr2::mapped_weight(b, "dit.positive_hidden", {text_rows, hidden});
    if (!m.visual || !m.text || !m.ids || !m.positive) return RAD_E_INVAL;

    m.iota = iota_op(b, text_rows, 0, 1, m.ids);
    m.lookup = rw(b, RAD_OP(b, "embed_lookup", RAD_PARAMS(RAD_RANGE("M", 1, text_rows),
                  RAD_INT("n_vocab", text_rows), RAD_INT("n_embd", hidden), RAD_STR("dtype", "bf16")),
                  RAD_WEIGHTS(m.positive)), {m.ids}, {m.text});
    if (!m.iota || !m.lookup) return RAD_E_NOKERNEL;
    seedvr2::BlockWeights vid_weights("dit.block0.vid"), txt_weights("dit.block0.txt");
    return m.qkv.declare(b, "dit.block0", rows, text_rows, m.visual, m.text, vid_weights, txt_weights);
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
    if (RAD_ISSUE_N(c, m.iota, text_rows, brows(m.ids, text_rows)) < 0 ||
        RAD_ISSUE_N(c, m.lookup, text_rows, brows(m.ids, text_rows), RAD_W(m.positive),
                    brows(m.text, text_rows)) < 0) return;
    if (m.qkv.run(c, m.layout, m.visual, m.text, text_rows) < 0) rad_step_fail(c, "SeedVR2 visual QKV partition failed");
}
} // namespace seedvr2_block0_input

RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2_block0_input, "seedvr2_3b_block0_input", "", "0.1", "SeedVR2 3B block zero QKV")
