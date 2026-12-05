// Trained attention on the host. Input rows are already in NABLA local-patch order.
#pragma once

#include "attention.h"

namespace kandinsky_video_sr {

struct HeadWeights {
    RadTensor weight, bias;  // all Q rows, then all K rows, then all V rows
    RadTensor query_gain, key_gain;
};

struct HeadOps {
    RadLaunchFn gemm_nt_bias, qk_norm_rope, seg_mean, attn_cross;
};

inline int project_linear(RadLaunchFn gemm_nt_bias, RadTensor weight, RadTensor bias,
                        RadTensor hidden, RadTensor output) {
    RadTensor tensors[] = {hidden, weight, bias, {}, output};
    RadParam params[] = {RAD_INT("N", weight.shape[0]), RAD_INT("K", weight.shape[1])};
    RadArgs args{tensors, 5, params, 2};
    return gemm_nt_bias(&args, nullptr);
}

inline std::vector<float> head_positions(const NablaGrid& grid) {
    const size_t rows = grid.gather.size();
    const int width = grid.cols * grid.side, height = grid.rows * grid.side;
    std::vector<float> pos(3 * rows);
    for (size_t i = 0; i < rows; ++i) {
        const int r = grid.gather[i];
        pos[i] = float(r / width / height);
        pos[rows + i] = float(r / width % height) / 2;
        pos[2 * rows + i] = float(r % width) / 2;
    }
    return pos;
}

inline int normalise_rotate_head(RadLaunchFn qk_norm_rope, const HeadWeights& w,
                                 RadTensor qkv, std::vector<float>& pos) {
    const int64_t rows = qkv.shape[0], heads = qkv.shape[1] / 192;
    RadTensor tensors[] = {qkv, {pos.data(), RAD_F32, 2, {3, rows}, {rows, 1}}, w.query_gain, w.key_gain};
    RadParam params[] = {RAD_INT("head_dim", 64), RAD_INT("n_head", heads), RAD_INT("n_head_kv", heads),
                         RAD_STR("sections", "8 12 12"), RAD_STR("mode", "gptj_blocks"),
                         RAD_F64("eps", std::numeric_limits<float>::epsilon())};
    RadArgs args{tensors, 4, params, 6};
    return qk_norm_rope(&args, nullptr);
}

inline int pool_head(RadLaunchFn seg_mean, NablaGrid& grid, RadTensor qkv, std::vector<float>& means) {
    const int blocks = grid.blocks();
    const int channels = 2 * (qkv.shape[1] / 3);
    qkv.shape[1] = channels;  // Q and K share the original QKV row stride.
    std::vector<uint16_t> pooled(size_t(blocks) * channels);
    RadTensor tensors[] = {qkv,
                           {grid.cu.data(), RAD_I32, 1, {blocks + 1}, {1}},
                           {pooled.data(), RAD_BF16, 2, {blocks, channels}, {channels, 1}}};
    RadParam width = RAD_INT("n", channels);
    RadArgs args{tensors, 3, &width, 1};
    int rc = seg_mean(&args, nullptr);
    if (rc != RAD_OK) return rc;
    means.resize(pooled.size());
    std::transform(pooled.begin(), pooled.end(), means.begin(), rad_bf16_to_f32);
    return RAD_OK;
}

// Output is contiguous [packed token, head, channel]. Each head selects its own KV blocks.
inline int learned_heads_bf16(const HeadOps& ops, NablaGrid& grid, const HeadWeights& w,
                              RadTensor hidden, uint16_t* out) {
    const int rows = static_cast<int>(grid.gather.size()), blocks = grid.blocks();
    if (hidden.dtype != RAD_BF16 || hidden.rank != 2 || hidden.shape[0] != rows || hidden.shape[1] != 1792)
        return RAD_E_SHAPE;
    if (w.weight.rank != 2 || w.weight.shape[1] != 1792) return RAD_E_SHAPE;
    const int heads = w.weight.shape[0] / 192;
    if (heads < 1 || heads > 28 || w.weight.shape[0] != heads * 192) return RAD_E_SHAPE;
    const int width = heads * 64, stride = 3 * width;
    std::vector<uint16_t> storage(size_t(rows) * stride);
    RadTensor qkv{storage.data(), RAD_BF16, 2, {rows, stride}, {stride, 1}};
    int rc = project_linear(ops.gemm_nt_bias, w.weight, w.bias, hidden, qkv);
    if (rc != RAD_OK) return rc;
    auto pos = head_positions(grid);
    rc = normalise_rotate_head(ops.qk_norm_rope, w, qkv, pos);
    if (rc != RAD_OK) return rc;
    std::vector<float> means;
    rc = pool_head(ops.seg_mean, grid, qkv, means);
    if (rc != RAD_OK) return rc;
    for (int head = 0; head < heads; ++head) {
        const int h = head * 64;
        for (int b = 0; b < blocks; ++b) {
            const float* q = means.data() + size_t(b) * 2 * width + h;
            auto mask = nabla_mask_row(grid, b, q, means.data() + width + h, 64, 2 * width, true);
            rc = nabla_attention_bf16(ops.attn_cross, grid, b, mask, stride, storage.data() + h,
                                      storage.data() + width + h, storage.data() + 2 * width + h,
                                      out + h, width);
            if (rc != RAD_OK) return rc;
        }
    }
    return RAD_OK;
}

inline int learned_attention_bf16(const HeadOps& ops, NablaGrid& grid, const HeadWeights& w,
                                  RadTensor output_weight, RadTensor output_bias, RadTensor hidden,
                                  RadTensor joined_heads, RadTensor output) {
    constexpr int width = 1792;
    const int64_t rows = grid.gather.size();
    if (w.weight.shape[0] != 3 * width || output_weight.shape[0] != width ||
        output_weight.shape[1] != width || joined_heads.dtype != RAD_BF16 || joined_heads.rank != 2 ||
        joined_heads.shape[0] != rows || joined_heads.shape[1] != width ||
        !rad_tensor_is_contiguous(&joined_heads) || output.dtype != RAD_BF16 || output.rank != 2 ||
        output.shape[0] != rows || output.shape[1] != width) return RAD_E_SHAPE;
    int rc = learned_heads_bf16(ops, grid, w, hidden, static_cast<uint16_t*>(joined_heads.data));
    if (rc != RAD_OK) return rc;
    return project_linear(ops.gemm_nt_bias, output_weight, output_bias, joined_heads, output);
}

}  // namespace kandinsky_video_sr
