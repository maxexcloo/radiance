// SPDX-License-Identifier: Apache-2.0
#include "joint_attention.h"

namespace seedvr2_block0_mmrope {
using namespace rad::arch;
using seedvr2::WindowRotaryLayout;

using Block = seedvr2::WindowJointAttention;
constexpr int text_rows = Block::text_rows;
static Block models[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta*, const RadBuildCtx* ctx) {
    int slot = rad_build_slot(ctx);
    if (ctx->world_size != 1 || ctx->rank || slot < 0 || slot >= RAD_MAX_SLOTS) return RAD_E_INVAL;
    const int64_t visual = ctx->max_tok - text_rows;
    if (visual < 1 || ctx->max_tok > INT32_MAX) return RAD_E_SHAPE;
    auto vid = decl_b(b, "dit.block0.window_qkv", RAD_BF16, {visual, Block::qkv_width}, RAD_BUF_PERSIST);
    auto txt = decl_b(b, "dit.block0.txt.qkv", RAD_BF16, {text_rows, Block::qkv_width}, RAD_BUF_PERSIST);
    if (!vid || !txt) return RAD_E_INVAL;
    seedvr2::BlockWeights vid_weights("dit.block0.vid"), txt_weights("dit.block0.txt");
    return models[slot].declare(b, "dit.block0", ctx->max_tok, visual, vid, txt, vid_weights, txt_weights);
}

static void step(RadCtx* c, const RadBatch* batch) {
    auto& block = models[rad_slot(c)];
    const auto* tile = batch->gen_b;
    if (batch->gen != RAD_GEN_PASS_DENOISE || !tile || tile->dec_height < 1 || tile->dec_width < 1 ||
        tile->dec_height % 16 || tile->dec_width % 16 || batch->n_tok > block.capacity - text_rows ||
        int64_t(tile->dec_height / 16) * (tile->dec_width / 16) != batch->n_tok) {
        rad_step_fail(c, "SeedVR2 MM-RoPE requires an aligned still within joint row capacity");
        return;
    }
    // Block zero is regular. The isolated fixture also exercises the clipped odd-block layout.
#ifdef SEEDVR2_TEST_SHIFTED
    constexpr bool shifted = true;
#else
    constexpr bool shifted = false;
#endif
    if (block.run(c, seedvr2::still_windows(tile->dec_height / 16, tile->dec_width / 16, shifted)) < 0)
        rad_step_fail(c, "SeedVR2 window attention failed");
}
} // namespace seedvr2_block0_mmrope

RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2_block0_mmrope, "seedvr2_3b_block0_mmrope", "", "0.1", "SeedVR2 block-zero window attention")
