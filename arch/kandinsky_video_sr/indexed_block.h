// Host replay of one packed BF16 visual transformer block at a time.
#pragma once

#include "block.h"

#include <fstream>
#include <string>

namespace kandinsky_video_sr {

inline int run_indexed_block(const BlockOps& ops, NablaGrid& grid, const std::string& directory, int index,
                            const float* time_embedding, RadTensor hidden, RadTensor output) {
    constexpr int width = 1792, inner = 7168, channels = 6 * width, time = 512;
    constexpr size_t words = 4 * width * width + 4 * width + 128 + channels * (time + 1) + 2 * width * inner;
    if (index < 0 || index >= 32) return RAD_E_INVAL;
    std::ifstream file(directory + "/visual_block_" + std::to_string(index) + ".bf16", std::ios::binary | std::ios::ate);
    if (!file) return RAD_E_IO;
    if (file.tellg() != static_cast<std::streamoff>(words * sizeof(uint16_t))) return RAD_E_FORMAT;
    file.seekg(0);
    std::vector<uint16_t> weights(words);
    if (!file.read(reinterpret_cast<char*>(weights.data()), words * sizeof(uint16_t))) return RAD_E_IO;
    auto* cursor = weights.data();
    auto matrix = [&](int rows, int cols) {
        RadTensor view{cursor, RAD_BF16, 2, {rows, cols}, {cols, 1}};
        cursor += rows * cols;
        return view;
    };
    auto vector = [&](int n) {
        RadTensor view{cursor, RAD_BF16, 1, {n}, {1}};
        cursor += n;
        return view;
    };
    HeadWeights head{matrix(3 * width, width), vector(3 * width), vector(64), vector(64)};
    auto out = matrix(width, width), out_bias = vector(width);
    auto modulation = matrix(channels, time), mod_bias = vector(channels);
    auto up = matrix(inner, width), down = matrix(width, inner);
    uint16_t params[channels];
    int rc = project_modulation(ops, modulation, mod_bias, time_embedding, params);
    if (rc != RAD_OK) return rc;
    const auto rows = static_cast<int64_t>(grid.gather.size());
    std::vector<uint16_t> work(rows * width), skip(rows * width);
    RadTensor update{work.data(), RAD_BF16, 2, {rows, width}, {width, 1}};
    RadTensor residual{skip.data(), RAD_BF16, 2, {rows, width}, {width, 1}};
    rc = attention_residual_bf16(ops, grid, head, out, out_bias, hidden, params, update, residual);
    if (rc != RAD_OK) return rc;
    return feed_forward_residual_bf16(ops, residual, params + 3 * width, up, down, output);
}

inline int run_visual_blocks(const BlockOps& ops, NablaGrid& grid, const std::string& directory, int depth,
                             const float* time_embedding, RadTensor state) {
    if (depth < 1 || depth > 32) return RAD_E_INVAL;
    for (int index = 0; index < depth; ++index) {
        int rc = run_indexed_block(ops, grid, directory, index, time_embedding, state, state);
        if (rc != RAD_OK) return rc;
    }
    return RAD_OK;
}

}  // namespace kandinsky_video_sr
