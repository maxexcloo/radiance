// SPDX-License-Identifier: Apache-2.0
#include "block_branches.h"

namespace seedvr2_block0_feedforward {
using namespace rad::arch;

constexpr int hidden = seedvr2::WindowAttentionRows::hidden;
constexpr int text_rows = seedvr2::WindowRotaryLayout::text_rows;

struct Block {
    int64_t capacity;
    seedvr2::FeedForward visual, text;
};
static Block models[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta*, const RadBuildCtx* ctx) {
    const int slot = rad_build_slot(ctx);
    if (ctx->world_size != 1 || ctx->rank || slot < 0 || slot >= RAD_MAX_SLOTS) return RAD_E_INVAL;
    if (ctx->max_tok < 1) return RAD_E_SHAPE;
    auto& m = models[slot];
    m.capacity = ctx->max_tok;
    auto vid = decl_b(b, "dit.block0.vid.post_attention", RAD_BF16, {m.capacity, hidden}, RAD_BUF_PERSIST);
    auto txt = decl_b(b, "dit.block0.txt.post_attention", RAD_BF16, {text_rows, hidden}, RAD_BUF_PERSIST);
    seedvr2::BlockWeights vid_weights("dit.block0.vid"), txt_weights("dit.block0.txt");
    RAD_ARCH_TRY(m.visual.declare(b, "dit.block0.vid", m.capacity, vid, vid_weights));
    return m.text.declare(b, "dit.block0.txt", text_rows, txt, txt_weights);
}

static void step(RadCtx* c, const RadBatch* batch) {
    auto& m = models[rad_slot(c)];
    if (batch->gen != RAD_GEN_PASS_DENOISE || batch->n_tok < 1 || batch->n_tok > m.capacity ||
        m.visual.run(c, batch->n_tok) < 0 || m.text.run(c, text_rows) < 0)
        rad_step_fail(c, "SeedVR2 block-zero feedforward residual failed");
}
} // namespace seedvr2_block0_feedforward

RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2_block0_feedforward, "seedvr2_3b_block0_feedforward", "", "0.1", "SeedVR2 SwiGLU residual")
