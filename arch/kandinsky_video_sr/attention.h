// Host BF16 attention for one packed NABLA query block and one 64-channel head.
#pragma once

#include "nabla.h"

namespace kandinsky_video_sr {

// q, k and v start at their head in packed rows; out has its own row pitch.
// The synchronous host attn_cross kernel consumes only the visible K/V rows.
inline int nabla_attention_bf16(RadLaunchFn attn_cross, const NablaGrid& grid, int block,
                                const std::vector<uint8_t>& selected, int stride,
                                uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, int out_stride) {
    constexpr int dim = 64, tokens = NablaGrid::tokens_per_block;
    if (block < 0 || block >= grid.blocks() || selected.size() != size_t(grid.blocks()) || stride < dim || out_stride < dim)
        return RAD_E_SHAPE;
    const auto offset = [&](int row) { return static_cast<size_t>(row) * stride; };
    const int key_rows = tokens * std::count_if(selected.begin(), selected.end(), [](uint8_t x) { return x != 0; });
    std::vector<uint16_t> keys(static_cast<size_t>(key_rows) * dim), values(keys.size());
    size_t dst = 0;
    for (int b = 0; b < grid.blocks(); ++b) {
        if (!selected[b]) continue;
        for (int row = grid.cu[b]; row < grid.cu[b + 1]; ++row) {
            std::copy_n(k + offset(row), dim, keys.data() + dst);
            std::copy_n(v + offset(row), dim, values.data() + dst);
            dst += dim;
        }
    }

    // The ABI requires present operands even when cu_k describes an empty run.
    int32_t cu[] = {0, tokens}, cu_k[] = {0, key_rows};
    auto matrix = [](uint16_t* data, int rows, int pitch) {
        return RadTensor{data, RAD_BF16, 2, {rows, dim}, {pitch, 1}};
    };
    const size_t start = offset(grid.cu[block]);
    RadTensor tensors[] = {
        matrix(q + start, tokens, stride),
        matrix(key_rows ? keys.data() : q, key_rows, dim),
        matrix(key_rows ? values.data() : q, key_rows, dim),
        {cu, RAD_I32, 1, {2}, {1}}, {cu_k, RAD_I32, 1, {2}, {1}},
        matrix(out + static_cast<size_t>(grid.cu[block]) * out_stride, tokens, out_stride)
    };
    RadParam head_dim{"head_dim", RAD_P_INT, dim};
    RadArgs args{};
    args.t = tensors;
    args.n_t = 6;
    args.p = &head_dim;
    args.n_p = 1;
    return attn_cross(&args, nullptr);
}

}  // namespace kandinsky_video_sr
