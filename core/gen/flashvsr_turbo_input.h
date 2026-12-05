#pragma once

#include "flashvsr_turbo_host.h"
#include "rad_wan_dit.h"

#include <algorithm>
#include <array>
#include <vector>

namespace flashvsr {

// One stream chunk: contiguous BF16 noise [1,16,4,H,W] and four successive
// linear_layers.0 outputs [H/2,W/2,1536]. Row order at block 0 is (t,y,x).
inline std::vector<uint16_t> turbo_block0_input(RadLaunchFn gemm, const TurboProjection& patch,
        int height, int width, TurboBF16 noise, const std::array<TurboBF16, 4>& conditions) {
    int64_t rows;
    if (height % 2 || width % 2 || !rad_wan_dit::grid_rows(4, height / 2, width / 2, rows) ||
        noise.size() != std::size_t(rows) * 64)
        throw std::invalid_argument("invalid FlashVSR+ noisy latent chunk");
    const int spatial = int(rows / 4);
    const auto plane = std::size_t(spatial) * 1536;
    for (auto condition : conditions)
        if (condition.size() != plane) throw std::invalid_argument("invalid FlashVSR+ LQ condition grid");

    std::vector<uint16_t> out(4 * plane);
    constexpr int slab = 64;
    std::array<uint16_t, slab * 64> packed;
    for (int t = 0; t < 4; ++t) {
        for (int start = 0; start < spatial; start += slab) {
            const int count = std::min(slab, spatial - start);
            for (int r = 0; r < count; ++r) {
                const int y = (start + r) / (width / 2), x = (start + r) % (width / 2);
                for (int c = 0; c < 16; ++c)
                    for (int dy = 0; dy < 2; ++dy)
                        for (int dx = 0; dx < 2; ++dx) {
                            const auto k = (c * 2 + dy) * 2 + dx;
                            packed[r * 64 + k] = noise[((std::size_t(c * 4 + t) * height + 2 * y + dy) * width) + 2 * x + dx];
                        }
            }
            auto target = std::span(out).subspan(t * plane + std::size_t(start) * 1536, count * 1536);
            auto condition = conditions[t].subspan(std::size_t(start) * 1536, count * 1536);
            turbo_project(gemm, patch, std::span(packed).first(count * 64), target, count, "none", condition);
        }
    }
    return out;
}

} // namespace flashvsr
