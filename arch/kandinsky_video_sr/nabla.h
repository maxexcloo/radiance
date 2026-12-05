// Kandinsky Video SR 2.0 NABLA geometry, Diffusers v0.42.0 transformer_kandinsky6_sr.py.
#pragma once

#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace kandinsky_video_sr {

struct NablaGrid {
    static constexpr int side = 8;
    static constexpr int tokens_per_block = side * side;
    const int frames, rows, cols;  // 1 x 8 x 8 blocks
    std::vector<int32_t> gather;  // gather_rows packs THW rows; scatter_rows reverses it
    std::vector<int32_t> cu;      // seg_mean boundaries for post-RoPE Q and K

    NablaGrid(int t, int h, int w) : frames(t), rows(h / side), cols(w / side) {
        if (t < 1 || h < side || w < side || h % side || w % side ||
            t > std::numeric_limits<int32_t>::max() / h / w)
            throw std::invalid_argument("invalid NABLA token grid");
        gather.reserve(t * h * w);
        cu.reserve(blocks() + 1);
        for (int frame = 0; frame < frames; ++frame)
            for (int y = 0; y < h; y += side)
                for (int x = 0; x < w; x += side) {
                    cu.push_back(static_cast<int32_t>(gather.size()));
                    for (int dy = 0; dy < side; ++dy)
                        for (int dx = 0; dx < side; ++dx)
                            gather.push_back((frame * h + y + dy) * w + x + dx);
                }
        cu.push_back(static_cast<int32_t>(gather.size()));
    }

    int blocks() const { return frames * rows * cols; }

    bool local(int query, int key) const {
        return std::abs(query / (rows * cols) - key / (rows * cols)) <= 5 &&
               std::abs(query / cols % rows - key / cols % rows) <= 3 &&
               std::abs(query % cols - key % cols) <= 3;
    }
};

// One query block of one head. Keys start at the same head in pooled
// [block, heads * dim] rows. The output marks full 64-token KV blocks.
inline std::vector<uint8_t> nabla_mask_row(const NablaGrid& grid, int block,
                                            const float* query, const float* keys,
                                            int dim, int stride, bool bf16 = false) {
    auto round_output = [bf16](float value) {
        return bf16 ? rad_bf16_to_f32(rad_f32_to_bf16(value)) : value;
    };
    const int count = grid.blocks();
    std::vector<float> weights(count);
    for (int k = 0; k < count; ++k) {
        const float* key = keys + static_cast<size_t>(k) * stride;
        const float dot = std::inner_product(query, query + dim, key, 0.0f);
        weights[k] = round_output(round_output(dot) / std::sqrt(float(dim)));
    }
    const float peak = *std::max_element(weights.begin(), weights.end());
    float total = 0;
    for (float& weight : weights) {
        weight = std::exp(weight - peak);
        total += weight;
    }

    for (float& weight : weights) weight = round_output(weight / total);

    std::vector<int> order(count);
    std::iota(order.begin(), order.end(), 0);
    // Equal scores retain key order; Torch does not specify an order for ties.
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return weights[a] < weights[b]; });
    std::vector<uint8_t> selected(count);
    float mass = 0;
    for (int k : order) {
        mass += weights[k];
        selected[k] = round_output(mass) >= round_output(0.2f) || grid.local(block, k);
    }
    return selected;
}

}  // namespace kandinsky_video_sr
