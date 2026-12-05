// Kandinsky Video SR transformer block residuals on packed BF16 hidden states.
#pragma once

#include "head.h"

namespace kandinsky_video_sr {

struct BlockOps {
    HeadOps head;
    RadLaunchFn timestep_embed, silu, layernorm, mul, add, gelu;
};

struct TimeWeights {
    RadTensor first, first_bias, second, second_bias, pooled_bias;
};

inline int block_launch(RadLaunchFn fn, std::initializer_list<RadTensor> tensors,
                        std::initializer_list<RadParam> params = {}) {
    RadArgs args{tensors.begin(), static_cast<int>(tensors.size()), params.begin(), static_cast<int>(params.size())};
    return fn(&args, nullptr);
}

inline int embed_timestep(const BlockOps& ops, const TimeWeights& w, float timestep, float* time_embedding) {
    constexpr int width = 1792, time_dim = 512;
    float sinusoidal[width], first[time_dim];
    RadTensor step{&timestep, RAD_F32, 1, {1}, {1}};
    RadTensor waves{sinusoidal, RAD_F32, 2, {1, width}, {width, 1}};
    RadTensor act{first, RAD_F32, 2, {1, time_dim}, {time_dim, 1}};
    RadTensor temb{time_embedding, RAD_F32, 2, {1, time_dim}, {time_dim, 1}};
    int rc = block_launch(ops.timestep_embed, {step, waves}, {RAD_INT("n", width), RAD_F64("scale", 1.0)});
    if (rc != RAD_OK) return rc;
    rc = project_linear(ops.head.gemm_nt_bias, w.first, w.first_bias, waves, act);
    if (rc != RAD_OK) return rc;
    rc = block_launch(ops.silu, {act, act});
    if (rc != RAD_OK) return rc;
    rc = project_linear(ops.head.gemm_nt_bias, w.second, w.second_bias, act, temb);
    if (rc != RAD_OK) return rc;
    return block_launch(ops.add, {temb, w.pooled_bias, temb}, {RAD_INT("n", time_dim)});
}

inline int project_modulation(const BlockOps& ops, RadTensor weight, RadTensor bias,
                              const float* time_embedding, uint16_t* params) {
    constexpr int time_dim = 512;

    // The time MLP stays FP32. The BF16-loaded visual_modulation casts before SiLU.
    uint16_t narrow[time_dim];
    std::transform(time_embedding, time_embedding + time_dim, narrow, rad_f32_to_bf16);
    RadTensor cond{narrow, RAD_BF16, 2, {1, time_dim}, {time_dim, 1}};
    int rc = block_launch(ops.silu, {cond, cond});
    if (rc != RAD_OK) return rc;
    const auto channels = weight.shape[0];
    RadTensor mod{params, RAD_BF16, 2, {1, channels}, {channels, 1}};
    return project_linear(ops.head.gemm_nt_bias, weight, bias, cond, mod);
}

inline int modulated_input(RadLaunchFn layernorm, RadTensor hidden, uint16_t* params, RadTensor conditioned) {
    constexpr int width = 1792;
    float gain[width];
    for (int i = 0; i < width; ++i) gain[i] = 1.0f + rad_bf16_to_f32(params[width + i]);
    // LayerNorm's affine epilogue applies the dynamic scale and shift before its one BF16 store.
    RadTensor scale{gain, RAD_F32, 1, {width}, {1}}, shift{params, RAD_BF16, 1, {width}, {1}};
    return block_launch(layernorm, {hidden, scale, shift, conditioned}, {RAD_INT("n", width), RAD_F64("eps", 1e-5)});
}

inline int gated_residual(const BlockOps& ops, RadTensor hidden, uint16_t* params,
                          RadTensor update, RadTensor residual) {
    const auto rows = hidden.shape[0], width = hidden.shape[1];
    // Upstream widens the gate, projected update and skip input, then narrows the sum once.
    std::vector<float> product(rows * width);
    RadTensor gated{product.data(), RAD_F32, 2, {rows, width}, {width, 1}};
    RadTensor gate{params + 2 * width, RAD_BF16, 1, {width}, {1}};
    int rc = block_launch(ops.mul, {update, gate, gated}, {RAD_INT("n", width)});
    if (rc != RAD_OK) return rc;
    return block_launch(ops.add, {hidden, gated, residual}, {RAD_INT("n", width)});
}

inline int attention_residual_bf16(const BlockOps& ops, NablaGrid& grid, const HeadWeights& w,
                                   RadTensor output_weight, RadTensor output_bias, RadTensor hidden,
                                   uint16_t* params, RadTensor update, RadTensor residual) {
    constexpr int width = 1792;
    const int64_t rows = grid.gather.size();
    std::vector<uint16_t> conditioned(rows * width), joined(rows * width);
    RadTensor input{conditioned.data(), RAD_BF16, 2, {rows, width}, {width, 1}};
    RadTensor heads{joined.data(), RAD_BF16, 2, {rows, width}, {width, 1}};
    if (hidden.dtype != RAD_BF16 || residual.dtype != RAD_BF16 || hidden.rank != 2 || residual.rank != 2 ||
        hidden.shape[0] != rows || residual.shape[0] != rows || hidden.shape[1] != width ||
        residual.shape[1] != width) return RAD_E_SHAPE;
    int rc = modulated_input(ops.layernorm, hidden, params, input);
    if (rc != RAD_OK) return rc;
    rc = learned_attention_bf16(ops.head, grid, w, output_weight, output_bias, input, heads, update);
    if (rc != RAD_OK) return rc;
    return gated_residual(ops, hidden, params, update, residual);
}

inline int feed_forward_residual_bf16(const BlockOps& ops, RadTensor hidden, uint16_t* params,
                                      RadTensor up, RadTensor down, RadTensor output) {
    const auto rows = hidden.shape[0], width = hidden.shape[1], inner = up.shape[0];
    std::vector<uint16_t> buffer(rows * width), activation(rows * inner);
    RadTensor branch{buffer.data(), RAD_BF16, 2, {rows, width}, {width, 1}};
    RadTensor expanded{activation.data(), RAD_BF16, 2, {rows, inner}, {inner, 1}};
    int rc = modulated_input(ops.layernorm, hidden, params, branch);
    if (rc != RAD_OK) return rc;
    rc = project_linear(ops.head.gemm_nt_bias, up, {}, branch, expanded);
    if (rc != RAD_OK) return rc;
    rc = block_launch(ops.gelu, {expanded, expanded});
    if (rc != RAD_OK) return rc;
    rc = project_linear(ops.head.gemm_nt_bias, down, {}, expanded, branch);
    if (rc != RAD_OK) return rc;
    return gated_residual(ops, hidden, params, branch, output);
}

}  // namespace kandinsky_video_sr
