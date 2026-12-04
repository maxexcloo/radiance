// SPDX-License-Identifier: Apache-2.0
#include "mmrope.h"

namespace seedvr2_block0_residual {
using namespace rad::arch;
constexpr int hidden = seedvr2::RotaryStream::heads * seedvr2::RotaryStream::lanes;
constexpr int text_rows = seedvr2::WindowRotaryLayout::text_rows;

struct Branch {
    rad_buf attention, residual, projected, updated;
    rad_weight weight, bias, gate;
    rad_op project, multiply, add;

    int declare(RadBuilder* b, const char* prefix, int64_t rows, const char* input, const char* skip) {
        Names names(prefix);
        const auto mapped = [b](const char* name, std::initializer_list<int64_t> shape) -> rad_weight {
            if (map_copy(b, name, name) < 0) return RAD_NULL_HANDLE;
            return decl_w(b, name, RAD_BF16, shape, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, grp_model());
        };
        weight = mapped(names.f("out.weight"), {hidden, hidden});
        bias = mapped(names.f("out.bias"), {hidden});
        gate = mapped(names.f("attn_gate"), {hidden});
        attention = decl_b(b, input, RAD_BF16, {rows, hidden}, RAD_BUF_PERSIST);
        residual = decl_b(b, skip, RAD_BF16, {rows, hidden}, RAD_BUF_PERSIST);
        projected = decl_b(b, names.f("projected"), RAD_BF16, {rows, hidden});
        updated = decl_b(b, names.f("post_attention"), RAD_BF16, {rows, hidden}, RAD_BUF_PERSIST);
        if (!weight || !bias || !gate || !attention || !residual || !projected || !updated) return RAD_E_INVAL;
        project = gemm_bias_op(b, rows, hidden, hidden, weight, bias, attention, projected);
        multiply = mulw_op(b, rows, hidden, gate, projected, updated);
        add = add_op(b, rows, hidden, updated, residual, updated);
        return project && multiply && add ? RAD_OK : RAD_E_NOKERNEL;
    }

    int run(RadCtx* c, int64_t rows) const {
        auto y = brows(updated, rows), x = brows(projected, rows);
        int status = RAD_ISSUE_N(c, project, rows, brows(attention, rows), RAD_W(weight), RAD_W(bias), RAD_NONE, x);
        if (status < 0) return status;
        status = RAD_ISSUE_N(c, multiply, rows, x, RAD_W(gate), y);
        if (status < 0) return status;
        return RAD_ISSUE_N(c, add, rows, y, brows(residual, rows), y);
    }
};

struct Block {
    int64_t capacity;
    Branch visual, text;
};
static Block models[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta*, const RadBuildCtx* ctx) {
    const int slot = rad_build_slot(ctx);
    if (ctx->world_size != 1 || ctx->rank || slot < 0 || slot >= RAD_MAX_SLOTS) return RAD_E_INVAL;
    if (ctx->max_tok < 1) return RAD_E_SHAPE;
    auto& m = models[slot];
    m.capacity = ctx->max_tok;
    RAD_ARCH_TRY(m.visual.declare(b, "dit.block0.vid", m.capacity, "dit.block0.restored", "dit.hidden"));
    return m.text.declare(b, "dit.block0.txt", text_rows, "dit.block0.pooled_text", "dit.txt_hidden");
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
