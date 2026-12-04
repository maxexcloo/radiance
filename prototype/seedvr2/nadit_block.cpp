// SPDX-License-Identifier: Apache-2.0
#include "block_branches.h"
#include "joint_attention.h"
#include "temporal_windows.h"

namespace seedvr2_nadit_block {
using namespace rad::arch;
using namespace seedvr2;

constexpr int text_rows = WindowRotaryLayout::text_rows, hidden = WindowAttentionRows::hidden;

struct Block {
    rad_buf vid_in, txt_in;
    bool shifted, final;
    rad_buf text_output;
    rad_op final_text_add;
    WindowQKV qkv;
    WindowJointAttention joint;
    AttentionResidual vid_attn, txt_attn;
    FeedForward vid_mlp, txt_mlp;

    int declare(RadBuilder* b, int index, bool shifted_windows, int64_t visual_capacity,
                int64_t joint_capacity, rad_buf visual, rad_buf text) {
        Names dit("dit");
        const char* prefix = dit.f("block%d", index);
        Names names(prefix);
        shifted = shifted_windows;
        vid_in = visual;
        txt_in = text;
        final = index == 31;
        const bool shared = index >= 10;
        BlockWeights visual_weights(names.f(shared ? "all" : "vid")), separate_text(names.f("txt"));
        auto& text_weights = shared ? visual_weights : separate_text;
        RAD_ARCH_TRY(qkv.declare(b, prefix, visual_capacity, text_rows, visual, text,
                                 visual_weights, text_weights, !final));
        RAD_ARCH_TRY(joint.declare(b, prefix, joint_capacity, visual_capacity, qkv.window.packed_qkv,
                                   qkv.txt.output, visual_weights, text_weights));
        RAD_ARCH_TRY(vid_attn.declare(b, names.f("vid"), visual_capacity, joint.restored, visual, visual_weights));
        RAD_ARCH_TRY(txt_attn.declare(b, names.f("txt"), text_rows, joint.pooled, text, text_weights, !final));
        RAD_ARCH_TRY(vid_mlp.declare(b, names.f("vid"), visual_capacity, vid_attn.updated, visual_weights));
        if (final) {
            // The vid_only MLP returns its text input, then the outer block adds the residual.
            text_output = decl_b(b, names.f("txt.output"), RAD_BF16, {text_rows, hidden}, RAD_BUF_PERSIST);
            if (!text_output) return RAD_E_INVAL;
            final_text_add = add_op(b, text_rows, hidden, txt_attn.updated, txt_attn.updated, text_output);
            return final_text_add ? RAD_OK : RAD_E_NOKERNEL;
        }
        RAD_ARCH_TRY(txt_mlp.declare(b, names.f("txt"), text_rows, txt_attn.updated, text_weights));
        text_output = txt_mlp.updated;
        return RAD_OK;
    }

    int run(RadCtx* c, const TemporalWindows& layout) {
        const int64_t rows = layout.rows.size();
        if (qkv.run(c, layout, vid_in, txt_in, text_rows) < 0 || joint.run_prepared(c, rows, layout) < 0 ||
            vid_attn.run(c, rows) < 0 || txt_attn.run(c, text_rows) < 0 ||
            vid_mlp.run(c, rows) < 0) return RAD_E_STATE;
        if (!final) return txt_mlp.run(c, text_rows);
        const auto x = brows(txt_attn.updated, text_rows);
        return RAD_ISSUE_N(c, final_text_add, text_rows, x, x, brows(text_output, text_rows));
    }
};

struct Model {
    std::vector<Block> blocks;
    int64_t capacity;
    std::array<TemporalWindows, 2> layouts;
};
static Model models[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    const int slot = rad_build_slot(ctx);
    if (ctx->world_size != 1 || ctx->rank || slot < 0 || slot >= RAD_MAX_SLOTS) return RAD_E_INVAL;
    const auto first = rad_meta_geti(meta, "seedvr2.first_block", 0);
    const auto count = rad_meta_geti(meta, "seedvr2.block_count", 1);
    if (first < 0 || first >= 32 || count < 1 || count > 32 - first ||
        ctx->max_tok <= text_rows || ctx->max_tok > INT32_MAX) return RAD_E_SHAPE;
    auto& m = models[slot];
    m.capacity = ctx->max_tok - text_rows;
    auto visual = decl_b(b, "dit.hidden", RAD_BF16, {m.capacity, hidden}, RAD_BUF_PERSIST);
    auto text = decl_b(b, "dit.txt_hidden", RAD_BF16, {text_rows, hidden}, RAD_BUF_PERSIST);
    if (!visual || !text) return RAD_E_INVAL;
    m.blocks.resize(count);
    int index = first;
    for (auto& block : m.blocks) {
        RAD_ARCH_TRY(block.declare(b, index, index % 2, m.capacity, ctx->max_tok, visual, text));
        visual = block.vid_mlp.updated;
        text = block.text_output;
        ++index;
    }
    return RAD_OK;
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
    // Each parity reuses its host layout until all the clip's block issues have completed.
    for (size_t i = 0; i < std::min<size_t>(2, m.blocks.size()); ++i) {
        const auto& block = m.blocks[i];
        auto& layout = m.layouts[block.shifted];
        layout = temporal_windows(grid, block.shifted, text_rows, WindowRotaryLayout::table_rows, block.joint.capacity);
        if (layout.rows.empty()) {
            rad_step_fail(c, "SeedVR2 transformer window geometry exceeds capacity");
            return;
        }
    }
    for (auto& block : m.blocks) {
        if (block.run(c, m.layouts[block.shifted]) < 0) {
            rad_step_fail(c, "SeedVR2 transformer block failed");
            return;
        }
    }
}
} // namespace seedvr2_nadit_block

RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2_nadit_block, "seedvr2_3b_nadit_block", "", "0.1", "SeedVR2 still transformer blocks")
