#pragma once

#include "flashvsr_turbo_host.h"
#include "rad_wan_dit.h"

#include <algorithm>
#include <array>
#include <vector>

namespace flashvsr {

struct TurboHeadWeights {
    TurboProjection projection;
    TurboBF16 modulation; // head.modulation [1,2,1536], shift then scale.
};

// Four temporal token grids [4,H,W,1536] to BF16 velocity [1,16,4,2H,2W].
inline std::vector<uint16_t> turbo_velocity(RadLaunchFn ln_mod, RadLaunchFn gemm,
        const TurboHeadWeights& weights, TurboBF16 time_embedding, TurboBF16 residual, int height, int width) {
    constexpr int dim = 1536, channels = 16, pitch = 4 * channels, slab = 64;
    int64_t rows;
    if (!rad_wan_dit::grid_rows(4, height, width, rows) || residual.size() != std::size_t(rows) * dim ||
        time_embedding.size() != dim || weights.modulation.size() != 2 * dim)
        throw std::invalid_argument("invalid FlashVSR+ output head dimensions");

    std::array<uint16_t, 2 * dim> modulation;
    for (int i = 0; i < 2 * dim; ++i)
        modulation[i] = rad_f32_to_bf16(rad_bf16_to_f32(weights.modulation[i]) + rad_bf16_to_f32(time_embedding[i % dim]));
    const auto scale = turbo_matrix(TurboBF16(modulation).last(dim), 1);
    std::vector<uint16_t> hidden(slab * dim), patches(slab * pitch), velocity(rows * pitch);
    for (int64_t start = 0; start < rows; start += slab) {
        const int n = int(std::min<int64_t>(slab, rows - start));
        int32_t bounds[] = {0, n};
        RadTensor cu{bounds, RAD_I32, 1, {2}, {1}};
        auto state = std::span(hidden).first(n * dim);
        auto projected = std::span(patches).first(n * pitch);
        launch_turbo_host(ln_mod, {turbo_matrix(residual.subspan(start * dim, n * dim), n), scale, cu, turbo_matrix(state, n)},
                          {RAD_INT("M", n), RAD_INT("n", dim), RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16")});
        for (std::size_t i = 0; i < state.size(); ++i)
            state[i] = rad_f32_to_bf16(rad_bf16_to_f32(state[i]) + rad_bf16_to_f32(modulation[i % dim]));
        turbo_project(gemm, weights.projection, state, projected, n);
        for (int r = 0; r < n; ++r) {
            const auto row = start + r;
            const auto top_left = (row / width) * 4 * width + 2 * (row % width);
            for (int dy = 0; dy < 2; ++dy)
                for (int dx = 0; dx < 2; ++dx) {
                    const auto pixel = top_left + dy * 2 * width + dx;
                    const auto src = rad_wan_dit::unpack_offset(pixel, 0, height, width, channels, pitch) - start * pitch;
                    for (int c = 0; c < channels; ++c)
                        velocity[c * (4 * rows) + pixel] = projected[src + c];
                }
        }
    }
    return velocity;
}

// One scheduler step from sigma 1 to 0. Reuse velocity storage for decoder input.
inline void turbo_latent_step(TurboBF16 noise, std::span<uint16_t> velocity) {
    if (noise.size() != velocity.size()) throw std::invalid_argument("invalid FlashVSR+ latent update dimensions");
    for (std::size_t i = 0; i < noise.size(); ++i)
        velocity[i] = rad_f32_to_bf16(rad_bf16_to_f32(noise[i]) - rad_bf16_to_f32(velocity[i]));
}

} // namespace flashvsr
