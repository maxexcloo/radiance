// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mmrope.h"
#include "modulated_projection.h"

namespace seedvr2 {
using namespace rad::arch;

struct AttentionResidual {
    static constexpr int hidden = WindowAttentionRows::hidden;
    rad_buf attention, residual, projected, updated;
    rad_weight weight, bias, gate;
    rad_op project, multiply, add;

    int declare(RadBuilder* b, const char* prefix, int64_t rows, rad_buf input, rad_buf skip) {
        Names names(prefix);
        weight = seedvr2::mapped_weight(b, names.f("out.weight"), {hidden, hidden});
        bias = seedvr2::mapped_weight(b, names.f("out.bias"), {hidden});
        gate = seedvr2::mapped_weight(b, names.f("attn_gate"), {hidden});
        attention = input;
        residual = skip;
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

struct FeedForward {
    static constexpr int hidden = WindowAttentionRows::hidden;
    static constexpr int expanded = 6912;
    rad_buf input, product, projected, updated;
    rad_weight down, gate;
    seedvr2::ModulatedProjection gate_up;
    rad_op activate, project, multiply, add;

    int declare(RadBuilder* b, const char* branch, int64_t rows, rad_buf skip) {
        Names names(branch);
        input = skip;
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

} // namespace seedvr2
