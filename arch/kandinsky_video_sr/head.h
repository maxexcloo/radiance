// One trained head on the host. Input rows are already in NABLA local-patch order.
#pragma once

#include "attention.h"

namespace kandinsky_video_sr {

struct HeadWeights {
    RadTensor weight, bias;  // concatenated Q, K, V rows: [192,1792], [192]
    RadTensor query_gain, key_gain;
};

struct HeadOps {
    RadLaunchFn gemm_nt_bias, qk_norm_rope, seg_mean, attn_cross;
};

inline int project_head(RadLaunchFn gemm_nt_bias, const HeadWeights& w,
                        RadTensor hidden, RadTensor qkv) {
    RadTensor tensors[] = {hidden, w.weight, w.bias, {}, qkv};
    RadParam params[] = {RAD_INT("N", 192), RAD_INT("K", 1792)};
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
    const int64_t rows = qkv.shape[0];
    RadTensor tensors[] = {qkv, {pos.data(), RAD_F32, 2, {3, rows}, {rows, 1}}, w.query_gain, w.key_gain};
    RadParam params[] = {RAD_INT("head_dim", 64), RAD_INT("n_head", 1), RAD_INT("n_head_kv", 1),
                         RAD_STR("sections", "8 12 12"), RAD_STR("mode", "gptj_blocks"),
                         RAD_F64("eps", std::numeric_limits<float>::epsilon())};
    RadArgs args{tensors, 4, params, 6};
    return qk_norm_rope(&args, nullptr);
}

inline int pool_head(RadLaunchFn seg_mean, NablaGrid& grid, uint16_t* qkv, std::vector<float>& means) {
    const int rows = static_cast<int>(grid.gather.size()), blocks = grid.blocks();
    std::vector<uint16_t> pooled(size_t(blocks) * 128);
    RadTensor tensors[] = {{qkv, RAD_BF16, 2, {rows, 128}, {192, 1}},
                           {grid.cu.data(), RAD_I32, 1, {blocks + 1}, {1}},
                           {pooled.data(), RAD_BF16, 2, {blocks, 128}, {128, 1}}};
    RadParam width = RAD_INT("n", 128);
    RadArgs args{tensors, 3, &width, 1};
    int rc = seg_mean(&args, nullptr);
    if (rc != RAD_OK) return rc;
    means.resize(pooled.size());
    std::transform(pooled.begin(), pooled.end(), means.begin(), rad_bf16_to_f32);
    return RAD_OK;
}

// Output is one contiguous [tokens,64] head. Pool Q and K together from the
// strided [Q|K|V] rows; seg_mean rounds both block means to BF16.
inline int learned_head_bf16(const HeadOps& ops, NablaGrid& grid, const HeadWeights& w,
                             RadTensor hidden, uint16_t* out) {
    const int rows = static_cast<int>(grid.gather.size()), blocks = grid.blocks();
    if (hidden.dtype != RAD_BF16 || hidden.rank != 2 || hidden.shape[0] != rows || hidden.shape[1] != 1792)
        return RAD_E_SHAPE;
    std::vector<uint16_t> storage(size_t(rows) * 192);
    RadTensor qkv{storage.data(), RAD_BF16, 2, {rows, 192}, {192, 1}};
    int rc = project_head(ops.gemm_nt_bias, w, hidden, qkv);
    if (rc != RAD_OK) return rc;
    auto pos = head_positions(grid);
    rc = normalise_rotate_head(ops.qk_norm_rope, w, qkv, pos);
    if (rc != RAD_OK) return rc;
    std::vector<float> means;
    rc = pool_head(ops.seg_mean, grid, storage.data(), means);
    if (rc != RAD_OK) return rc;
    for (int b = 0; b < blocks; ++b) {
        auto mask = nabla_mask_row(grid, b, means.data() + size_t(b) * 128, means.data() + 64, 64, 128, true);
        rc = nabla_attention_bf16(ops.attn_cross, grid, b, mask, 192, storage.data(), storage.data() + 64,
                                  storage.data() + 128, out, 64);
        if (rc != RAD_OK) return rc;
    }
    return RAD_OK;
}

}  // namespace kandinsky_video_sr
