// SPDX-License-Identifier: Apache-2.0
#include "nadit_block.h"

namespace seedvr2_nadit_block {
static Stack models[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    const int slot = rad_build_slot(ctx);
    if (ctx->world_size != 1 || ctx->rank || slot < 0 || slot >= RAD_MAX_SLOTS) return RAD_E_INVAL;
    const auto first = rad_meta_geti(meta, "seedvr2.first_block", 0);
    const auto count = rad_meta_geti(meta, "seedvr2.block_count", 1);
    if (first < 0 || first >= 32 || count < 1 || count > 32 - first ||
        ctx->max_tok <= text_rows || ctx->max_tok > INT32_MAX) return RAD_E_SHAPE;
    auto& m = models[slot];
    const auto capacity = ctx->max_tok - text_rows;
    auto visual = decl_b(b, "dit.hidden", RAD_BF16, {capacity, hidden}, RAD_BUF_PERSIST);
    auto text = decl_b(b, "dit.txt_hidden", RAD_BF16, {text_rows, hidden}, RAD_BUF_PERSIST);
    if (!visual || !text) return RAD_E_INVAL;
    return m.declare(b, first, count, capacity, ctx->max_tok, visual, text);
}

static void step(RadCtx* c, const RadBatch* batch) {
    auto& m = models[rad_slot(c)];
    std::array<int32_t, 3> grid;
    if (batch->gen == RAD_GEN_PASS_VSTEP) {
        const auto* clip = batch->vgen_b;
        if (!clip || clip->lane || clip->step || clip->n_steps != 1 || clip->geom.n_text != text_rows ||
            clip->geom.lat_frames < 1 || clip->geom.lat_h < 2 || clip->geom.lat_w < 2 ||
            clip->geom.lat_h % 2 || clip->geom.lat_w % 2) {
            rad_step_fail(c, "SeedVR2 video block requires one fresh conditioned patch grid");
            return;
        }
        grid = {clip->geom.lat_frames, clip->geom.lat_h / 2, clip->geom.lat_w / 2};
        const int64_t plane = int64_t(grid[1]) * grid[2];
        if (plane > m.capacity / grid[0] || plane * grid[0] + text_rows != batch->n_tok) {
            rad_step_fail(c, "SeedVR2 video block row count differs from the visual and text streams");
            return;
        }
    } else {
        const auto* tile = batch->gen_b;
        if (batch->gen != RAD_GEN_PASS_DENOISE || !tile || tile->dec_height <= 0 || tile->dec_width <= 0 ||
            tile->dec_height % 16 || tile->dec_width % 16 || batch->n_tok > m.capacity ||
            int64_t(tile->dec_height / 16) * (tile->dec_width / 16) != batch->n_tok) {
            rad_step_fail(c, "SeedVR2 requires an aligned still within visual capacity");
            return;
        }
        grid = {1, tile->dec_height / 16, tile->dec_width / 16};
    }
    if (m.run(c, grid) < 0) rad_step_fail(c, "SeedVR2 transformer window geometry or block failed");
}
} // namespace seedvr2_nadit_block

RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2_nadit_block, "seedvr2_3b_nadit_block", "", "0.1", "SeedVR2 still transformer blocks")
