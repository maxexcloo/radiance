// SPDX-License-Identifier: Apache-2.0
#include "block_branches.h"

namespace seedvr2_block0_residual {
using namespace rad::arch;
constexpr int hidden = seedvr2::RotaryStream::heads * seedvr2::RotaryStream::lanes;
constexpr int text_rows = seedvr2::WindowRotaryLayout::text_rows;

struct Block {
    int64_t capacity;
    seedvr2::AttentionResidual visual, text;
};
static Block models[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta*, const RadBuildCtx* ctx) {
    const int slot = rad_build_slot(ctx);
    if (ctx->world_size != 1 || ctx->rank || slot < 0 || slot >= RAD_MAX_SLOTS) return RAD_E_INVAL;
    if (ctx->max_tok < 1) return RAD_E_SHAPE;
    auto& m = models[slot];
    m.capacity = ctx->max_tok;
    const auto input = [b](const char* name, int64_t rows) {
        return decl_b(b, name, RAD_BF16, {rows, hidden}, RAD_BUF_PERSIST);
    };
    seedvr2::BlockWeights vid_weights("dit.block0.vid"), txt_weights("dit.block0.txt");
    RAD_ARCH_TRY(m.visual.declare(b, "dit.block0.vid", m.capacity, input("dit.block0.restored", m.capacity),
                                  input("dit.hidden", m.capacity), vid_weights));
    return m.text.declare(b, "dit.block0.txt", text_rows, input("dit.block0.pooled_text", text_rows),
                          input("dit.txt_hidden", text_rows), txt_weights);
}

static void step(RadCtx* c, const RadBatch* batch) {
    auto& m = models[rad_slot(c)];
    if (batch->gen != RAD_GEN_PASS_DENOISE || batch->n_tok < 1 || batch->n_tok > m.capacity ||
        m.visual.run(c, batch->n_tok) < 0 || m.text.run(c, text_rows) < 0)
        rad_step_fail(c, "SeedVR2 block-zero gated attention residual failed");
}
} // namespace seedvr2_block0_residual

RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2_block0_residual, "seedvr2_3b_block0_residual", "", "0.1", "SeedVR2 gated attention residual")
