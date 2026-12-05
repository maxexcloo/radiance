// SPDX-License-Identifier: Apache-2.0
#pragma once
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

struct Stack {
    std::vector<Block> blocks;
    int64_t capacity;
    std::array<TemporalWindows, 2> layouts;

    int declare(RadBuilder* b, int first, int count, int64_t visual_capacity, int64_t joint_capacity,
                rad_buf visual, rad_buf text) {
        capacity = visual_capacity;
        blocks.resize(count);
        int index = first;
        for (auto& block : blocks) {
            RAD_ARCH_TRY(block.declare(b, index, index % 2, capacity, joint_capacity, visual, text));
            visual = block.vid_mlp.updated;
            text = block.text_output;
            ++index;
        }
        return RAD_OK;
    }

    int run(RadCtx* c, const std::array<int32_t, 3>& grid) {
        for (size_t i = 0; i < std::min<size_t>(2, blocks.size()); ++i) {
            const auto& block = blocks[i];
            auto& layout = layouts[block.shifted];
            layout = temporal_windows(grid, block.shifted, text_rows, WindowRotaryLayout::table_rows, block.joint.capacity);
            if (layout.rows.empty() || int64_t(layout.rows.size()) > capacity) return RAD_E_SHAPE;
        }
        for (auto& block : blocks) RAD_ARCH_TRY(block.run(c, layouts[block.shifted]));
        return RAD_OK;
    }
};
} // namespace seedvr2_nadit_block
