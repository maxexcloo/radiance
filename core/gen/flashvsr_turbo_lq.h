#pragma once

#include "flashvsr_turbo_input.h"

#include <algorithm>
#include <array>
#include <limits>
#include <vector>

namespace flashvsr {

inline void turbo_lq_norm(RadLaunchFn op, TurboBF16 values, TurboBF16 gain,
                          std::span<uint16_t> output, int rows) {
    launch_turbo_host(op, {turbo_matrix(values, rows), turbo_vector(gain), turbo_matrix(output, rows)},
                      {RAD_INT("M", rows), RAD_INT("n", gain.size()), RAD_STR("act", "silu"),
                       RAD_STR("dtype", "bf16"), RAD_INT("round_length", 1)});
}

// First trained LQ stage. Input is resized, interleaved RGB8 in frame order.
// Output is [2, H/16, W/16, 2048] BF16 after conv1, norm1 and SiLU, including
// the two warm-up activations which upstream retains for conv2.
class TurboLQConv1 {
public:
    static constexpr int channels = 2048;
    static constexpr int taps = 3 * 16 * 16 * 4 * 3 * 3;

    TurboLQConv1(int height, int width) : height_(height), width_(width) {
        if (height <= 0 || width <= 0 || height % 16 || width % 16 ||
            std::size_t(height) > std::numeric_limits<std::size_t>::max() / width / 32)
            throw std::invalid_argument("FlashVSR+ LQ requires a positive 16-aligned RGB grid");
    }

    std::vector<uint16_t> chunk(RadLaunchFn gemm, RadLaunchFn l2norm, const TurboProjection& conv,
                                TurboBF16 gain, std::span<const uint8_t> rgb) {
        const auto bytes = std::size_t(height_) * width_ * 3;
        const bool first = history_.empty();
        if (rgb.size() != (first ? 1 : 4) * bytes || gain.size() != channels)
            throw std::invalid_argument("invalid FlashVSR+ LQ clip or norm1 gain");
        std::array<const uint8_t*, 6> frames;
        if (first) frames.fill(rgb.data());
        else {
            frames[0] = history_.data();
            frames[1] = history_.data() + bytes;
            for (int t = 0; t < 4; ++t) frames[t + 2] = rgb.data() + t * bytes;
        }

        const int h = height_ / 16, w = width_ / 16;
        const auto grid = std::size_t(h) * w;
        const auto& normalised = rgb_bf16();
        constexpr int slab = 8;
        std::vector<uint16_t> patch(slab * taps), values(slab * channels), output(2 * grid * channels);
        for (std::size_t start = 0; start < 2 * grid; start += slab) {
            const int rows = int(std::min<std::size_t>(slab, 2 * grid - start));
            for (int r = 0; r < rows; ++r) {
                const auto row = start + r;
                const int t = int(row / grid) * 2, y = int(row % grid / w), x = int(row % w);
                auto* dst = patch.data() + r * taps;
                // PyTorch Conv3d weights store [out, unshuffled channel, dt, dy, dx].
                for (int dt = 0; dt < 4; ++dt)
                    for (int dy = 0; dy < 3; ++dy)
                        for (int dx = 0; dx < 3; ++dx) {
                            const int py = std::clamp(y + dy - 1, 0, h - 1) * 16;
                            const int px = std::clamp(x + dx - 1, 0, w - 1) * 16;
                            const int tap = (dt * 3 + dy) * 3 + dx;
                            for (int iy = 0; iy < 16; ++iy) {
                                const auto* src = frames[t + dt] + ((std::size_t(py + iy) * width_ + px) * 3);
                                for (int ix = 0; ix < 16; ++ix)
                                    for (int c = 0; c < 3; ++c) {
                                        const int ch = (c * 16 + iy) * 16 + ix;
                                        dst[ch * 36 + tap] = normalised[src[ix * 3 + c]];
                                    }
                            }
                        }
            }
            auto conv_rows = std::span(values).first(rows * channels);
            auto out_rows = std::span(output).subspan(start * channels, rows * channels);
            turbo_project(gemm, conv, std::span(patch).first(rows * taps), conv_rows, rows);
            turbo_lq_norm(l2norm, conv_rows, gain, out_rows, rows);
        }
        history_.resize(2 * bytes);
        std::copy_n(frames[4], bytes, history_.begin());
        std::copy_n(frames[5], bytes, history_.begin() + bytes);
        return output;
    }

private:
    static const std::array<uint16_t, 256>& rgb_bf16() {
        static const auto table = [] {
            std::array<uint16_t, 256> values{};
            for (int i = 0; i < 256; ++i) values[i] = rad_f32_to_bf16(i / 127.5f - 1.f);
            return values;
        }();
        return table;
    }

    int height_, width_;
    std::vector<uint8_t> history_;
};

struct TurboLQWeights {
    TurboProjection conv1, conv2, linear0;
    TurboBF16 norm1, norm2;
};

// Warm up with one RGB frame. Each subsequent four-frame clip yields one
// [H/16, W/16, 1536] raster-ordered condition for addition before block 0.
class TurboLQProjection {
public:
    static constexpr int channels = 3072;
    static constexpr int taps = TurboLQConv1::channels * 4 * 3 * 3;
    static constexpr int output_width = 1536;

    TurboLQProjection(int height, int width)
        : conv1_(height, width), h_(height / 16), w_(width / 16) {}

    std::vector<uint16_t> chunk(RadLaunchFn gemm, RadLaunchFn l2norm, const TurboLQWeights& weights,
                                std::span<const uint8_t> rgb) {
        if (weights.norm2.size() != channels)
            throw std::invalid_argument("invalid FlashVSR+ norm2 gain");
        // The RGB and feature histories must advance together if a kernel fails.
        auto next = conv1_;
        auto features = next.chunk(gemm, l2norm, weights.conv1, weights.norm1, rgb);
        std::vector<uint16_t> tokens;
        if (!previous_.empty()) {
            const auto grid = std::size_t(h_) * w_;
            tokens.resize(grid * output_width);
            constexpr int slab = 8;
            std::vector<uint16_t> patch(slab * taps), raw(slab * channels), activated(slab * channels);
            for (std::size_t start = 0; start < grid; start += slab) {
                const int rows = int(std::min<std::size_t>(slab, grid - start));
                for (int r = 0; r < rows; ++r) {
                    const int y = int((start + r) / w_), x = int((start + r) % w_);
                    auto* dst = patch.data() + r * taps;
                    for (int t = 0; t < 4; ++t) {
                        const auto& pair = t < 2 ? previous_ : features;
                        for (int dy = 0; dy < 3; ++dy) {
                            const int py = std::clamp(y + dy - 1, 0, h_ - 1);
                            for (int dx = 0; dx < 3; ++dx) {
                                const int px = std::clamp(x + dx - 1, 0, w_ - 1);
                                const auto pos = (t % 2) * grid + std::size_t(py) * w_ + px;
                                const auto* src = pair.data() + pos * TurboLQConv1::channels;
                                const int tap = (t * 3 + dy) * 3 + dx;
                                for (int c = 0; c < TurboLQConv1::channels; ++c)
                                    dst[c * 36 + tap] = src[c];
                            }
                        }
                    }
                }
                auto conv_rows = std::span(raw).first(rows * channels);
                auto norm_rows = std::span(activated).first(rows * channels);
                turbo_project(gemm, weights.conv2, std::span(patch).first(rows * taps), conv_rows, rows);
                turbo_lq_norm(l2norm, conv_rows, weights.norm2, norm_rows, rows);
                turbo_project(gemm, weights.linear0, norm_rows,
                              std::span(tokens).subspan(start * output_width, rows * output_width), rows);
            }
        }
        conv1_ = std::move(next);
        previous_ = std::move(features);
        return tokens;
    }

    // First chunk uses frame 0 for warm-up then frames 1..16. Later chunks
    // start immediately after the preceding chunk and use sixteen frames.
    std::vector<uint16_t> block0_input(RadLaunchFn gemm, RadLaunchFn l2norm, const TurboLQWeights& weights,
            const TurboProjection& patch, TurboBF16 noise, std::span<const uint8_t> rgb) {
        const bool warmup = previous_.empty();
        const auto bytes = std::size_t(h_) * w_ * 16 * 16 * 3;
        if (rgb.size() / bytes != (warmup ? 17u : 16u) || rgb.size() % bytes)
            throw std::invalid_argument("invalid FlashVSR+ RGB denoiser chunk");
        auto next = *this;
        if (warmup) {
            next.chunk(gemm, l2norm, weights, rgb.first(bytes));
            rgb = rgb.subspan(bytes);
        }
        std::array<std::vector<uint16_t>, 4> grids;
        std::array<TurboBF16, 4> conditions;
        for (int t = 0; t < 4; ++t) {
            grids[t] = next.chunk(gemm, l2norm, weights, rgb.first(4 * bytes));
            conditions[t] = grids[t];
            rgb = rgb.subspan(4 * bytes);
        }
        auto tokens = turbo_block0_input(gemm, patch, 2 * h_, 2 * w_, noise, conditions);
        *this = std::move(next);
        return tokens;
    }

private:
    TurboLQConv1 conv1_;
    int h_, w_;
    std::vector<uint16_t> previous_;
};

} // namespace flashvsr
