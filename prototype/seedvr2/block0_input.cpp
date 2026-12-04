// SPDX-License-Identifier: Apache-2.0
#include "window_attention.h"

namespace seedvr2_block0_input {
using namespace rad::arch;

constexpr int hidden = seedvr2::WindowAttentionRows::hidden, text_rows = 58, patch_pixels = 16;

static rad_weight mapped_weight(RadBuilder* b, const char* name, std::initializer_list<int64_t> shape) {
    if (map_copy(b, name, name) < 0) return RAD_NULL_HANDLE;
    return decl_w(b, name, RAD_BF16, shape, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, grp_model());
}

struct Branch {
    rad_weight scale, shift, projection;
    rad_buf work, qkv;
    rad_op norm, multiply, add, project;

    int declare(RadBuilder* b, const char* stream, int64_t capacity, rad_buf input) {
        Names names(stream);
        scale = mapped_weight(b, names.f("scale"), {hidden});
        shift = mapped_weight(b, names.f("shift"), {1, hidden});
        projection = mapped_weight(b, names.f("qkv.weight"), {3 * hidden, hidden});
        work = decl_b(b, names.f("modulated"), RAD_BF16, {capacity, hidden});
        qkv = decl_b(b, names.f("qkv"), RAD_BF16, {capacity, 3 * hidden});
        if (!scale || !shift || !projection || !work || !qkv) return RAD_E_INVAL;

        // The pinned CustomRMSNorm rounds the squares, mean, sqrt and division in BF16.
        norm = rw(b, RAD_OP(b, "pixel_norm", RAD_PARAMS(RAD_RANGE("M", 1, capacity),
                  RAD_INT("n", hidden), RAD_F64("eps", 1e-5), RAD_STR("form", "div"),
                  RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {input}, {work});
        multiply = mulw_op(b, capacity, hidden, scale, work, work);
        add = rw(b, RAD_OP(b, "table_add", RAD_PARAMS(RAD_RANGE("M", 1, capacity),
                 RAD_INT("n", hidden), RAD_INT("L", 1), RAD_STR("dtype", "bf16")),
                 RAD_WEIGHTS(shift)), {work}, {work});
        project = gemm_op(b, capacity, 3 * hidden, hidden, projection, work, qkv);
        return norm && multiply && add && project ? RAD_OK : RAD_E_NOKERNEL;
    }

    int step(RadCtx* c, rad_buf input, int64_t rows) const {
        const auto x = brows(work, rows);
        int status = RAD_ISSUE_N(c, norm, rows, brows(input, rows), x);
        if (status < 0) return status;
        status = RAD_ISSUE_N(c, multiply, rows, x, RAD_W(scale), x);
        if (status < 0) return status;
        status = RAD_ISSUE_N(c, add, rows, x, RAD_W(shift), x);
        if (status < 0) return status;
        return RAD_ISSUE_N(c, project, rows, x, RAD_W(projection), brows(qkv, rows));
    }
};

struct Block {
    rad_buf visual, text, ids;
    rad_weight positive;
    rad_op iota, lookup;
    Branch vid, txt;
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
    m.positive = mapped_weight(b, "dit.positive_hidden", {text_rows, hidden});
    if (!m.visual || !m.text || !m.ids || !m.positive) return RAD_E_INVAL;

    m.iota = iota_op(b, text_rows, 0, 1, m.ids);
    m.lookup = rw(b, RAD_OP(b, "embed_lookup", RAD_PARAMS(RAD_RANGE("M", 1, text_rows),
                  RAD_INT("n_vocab", text_rows), RAD_INT("n_embd", hidden), RAD_STR("dtype", "bf16")),
                  RAD_WEIGHTS(m.positive)), {m.ids}, {m.text});
    if (!m.iota || !m.lookup) return RAD_E_NOKERNEL;
    RAD_ARCH_TRY(m.vid.declare(b, "dit.block0.vid", rows, m.visual));
    RAD_ARCH_TRY(m.txt.declare(b, "dit.block0.txt", text_rows, m.text));
    m.window.indices = decl_b(b, "dit.block0.indices", RAD_I32, {rows}, RAD_BUF_PERSIST);
    m.window.visual_qkv = m.vid.qkv;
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
