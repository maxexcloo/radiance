// SPDX-License-Identifier: Apache-2.0
#include "mmrope.h"
#include "modulated_projection.h"

namespace seedvr2_block0_feedforward {
using namespace rad::arch;

constexpr int hidden = seedvr2::WindowAttentionRows::hidden;
constexpr int expanded = 6912; // SwiGLU rounds (2 * 2560 * 4 / 3) up to a multiple of 256.
constexpr int text_rows = seedvr2::WindowRotaryLayout::text_rows;

struct Branch {
    rad_buf input, product, projected, updated;
    rad_weight down, gate;
    seedvr2::ModulatedProjection gate_up;
    rad_op activate, project, multiply, add;

    int declare(RadBuilder* b, const char* branch, int64_t rows) {
        Names names(branch);
        input = decl_b(b, names.f("post_attention"), RAD_BF16, {rows, hidden}, RAD_BUF_PERSIST);
        product = decl_b(b, names.f("mlp.product"), RAD_BF16, {rows, expanded}, RAD_BUF_PERSIST);
        projected = decl_b(b, names.f("mlp.projected"), RAD_BF16, {rows, hidden});
        updated = decl_b(b, names.f("output"), RAD_BF16, {rows, hidden}, RAD_BUF_PERSIST);
        down = seedvr2::mapped_weight(b, names.f("mlp.out.weight"), {hidden, expanded});
        gate = seedvr2::mapped_weight(b, names.f("mlp.gate"), {hidden});
        if (!input || !product || !projected || !updated || !down || !gate) return RAD_E_INVAL;
        RAD_ARCH_TRY(gate_up.declare(b, names.f("mlp"), rows, input, "gate_up", 2 * expanded));
        activate = rw(b, RAD_OP(b, "act_mul", RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", expanded),
                      RAD_STR("act", "silu"), RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS),
                      {gate_up.output}, {product});
        project = gemm_op(b, rows, hidden, expanded, down, product, projected);
        multiply = mulw_op(b, rows, hidden, gate, projected, updated);
        add = add_op(b, rows, hidden, updated, input, updated);
        return activate && project && multiply && add ? RAD_OK : RAD_E_NOKERNEL;
    }

    int run(RadCtx* c, int64_t rows) const {
        int status = gate_up.step(c, input, rows);
        if (status < 0) return status;
        status = RAD_ISSUE_N(c, activate, rows, bcol(gate_up.output, 0, expanded, rows),
                             bcol(gate_up.output, expanded, expanded, rows), brows(product, rows));
        if (status < 0) return status;
        auto x = brows(projected, rows), y = brows(updated, rows);
        status = RAD_ISSUE_N(c, project, rows, brows(product, rows), RAD_W(down), x);
        if (status < 0) return status;
        status = RAD_ISSUE_N(c, multiply, rows, x, RAD_W(gate), y);
        if (status < 0) return status;
        return RAD_ISSUE_N(c, add, rows, y, brows(input, rows), y);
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
    RAD_ARCH_TRY(m.visual.declare(b, "dit.block0.vid", m.capacity));
    return m.text.declare(b, "dit.block0.txt", text_rows);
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
