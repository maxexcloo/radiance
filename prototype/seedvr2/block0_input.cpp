// SPDX-License-Identifier: Apache-2.0
#include "modulated_projection.h"

namespace seedvr2_block0_input {
using namespace rad::arch;

constexpr int hidden = seedvr2::WindowAttentionRows::hidden, text_rows = 58, patch_pixels = 16;

struct Block {
    rad_buf visual, text, ids;
    rad_weight positive;
    rad_op iota, lookup;
    seedvr2::ModulatedProjection vid, txt;
    seedvr2::WindowAttentionRows window;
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
    RAD_ARCH_TRY(m.vid.declare(b, "dit.block0.vid", rows, m.visual, "qkv", 3 * hidden));
    RAD_ARCH_TRY(m.txt.declare(b, "dit.block0.txt", text_rows, m.text, "qkv", 3 * hidden));
    m.window.indices = decl_b(b, "dit.block0.indices", RAD_I32, {rows}, RAD_BUF_PERSIST);
    m.window.visual_qkv = m.vid.output;
    m.window.packed_qkv = decl_b(b, "dit.block0.window_qkv", RAD_BF16, {rows, 3 * hidden});
    if (!m.window.indices || !m.window.packed_qkv) return RAD_E_INVAL;
    return m.window.declare_partition(b, rows);
}

static void step(RadCtx* c, const RadBatch* batch) {
    auto& m = models[rad_slot(c)];
    const auto* tile = batch->gen_b;
    const int64_t rows = batch->n_tok;
    if (batch->gen != RAD_GEN_PASS_DENOISE || !tile || rows < 1 || rows > m.window.capacity ||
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
                    brows(m.text, text_rows)) < 0 ||
        m.vid.step(c, m.visual, rows) < 0 || m.txt.step(c, m.text, text_rows) < 0) return;
    if (m.window.partition(c, m.layout) < 0) rad_step_fail(c, "SeedVR2 visual QKV partition failed");
}
} // namespace seedvr2_block0_input

RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2_block0_input, "seedvr2_3b_block0_input", "", "0.1", "SeedVR2 3B block zero QKV")
