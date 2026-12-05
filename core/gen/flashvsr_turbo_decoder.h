#pragma once

#include "flashvsr_turbo_host.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace flashvsr {

// decoder.1 is a biased 3x3 convolution; decoder.3 is the trained bias-free deepening convolution.
struct TurboDecoderStemWeights {
    TurboProjection first;
    TurboBF16 deepen;
};

// One decoder microstep. Latents are [1,16,T,H,W], RGB8 is [4T-3 or 4T,8H,8W,3].
// Return decoder.4 (ReLU) features in [T,H,W,512] order for the first MemBlock.
inline std::vector<uint16_t> turbo_decoder_stem(RadLaunchFn conv2d, const TurboDecoderStemWeights& weights,
        int frames, int height, int width, bool first, TurboBF16 latents, std::span<const uint8_t> rgb) {
    constexpr int packed = 784, out = 512;
    if (frames < 1 || frames > 4 || height < 1 || width < 1 ||
        std::size_t(height) > std::numeric_limits<std::size_t>::max() / width / (4 * packed * sizeof(uint16_t)))
        throw std::invalid_argument("invalid FlashVSR+ decoder microstep");
    const auto grid = std::size_t(height) * width;
    const int rgb_frames = 4 * frames - (first ? 3 : 0);
    if (rgb.size() != grid * 64 * 3 * rgb_frames || latents.size() != grid * frames * 16 ||
        weights.first.weight.size() != out * packed * 9 || weights.first.bias.size() != out ||
        weights.deepen.size() != out * out * 9)
        throw std::invalid_argument("invalid FlashVSR+ decoder inputs or weights");

    auto clamp = [](uint16_t x) {
        const auto divided = rad_f32_to_bf16(rad_bf16_to_f32(x) / 3.f);
        const auto tanh = rad_f32_to_bf16(std::tanh(rad_bf16_to_f32(divided)));
        return rad_f32_to_bf16(3.f * rad_bf16_to_f32(tanh));
    };
    static const auto clamped_rgb = [clamp] {
        std::array<uint16_t, 256> table;
        std::transform(turbo_rgb_bf16().begin(), turbo_rgb_bf16().end(), table.begin(), clamp);
        return table;
    }();
    std::array<uint16_t, out> zero_bias{};
    std::vector<uint16_t> input(grid * packed), hidden(grid * out), result(frames * grid * out);
    auto convolution = [&](TurboBF16 source, int channels, const TurboProjection& p, std::span<uint16_t> target) {
        launch_turbo_host(conv2d, {turbo_matrix(source, height), turbo_matrix(p.weight, out), turbo_vector(p.bias),
                                 turbo_matrix(target, height)},
                          {RAD_INT("cin", channels), RAD_INT("cout", out), RAD_INT("k", 3),
                           RAD_INT("stride", 1), RAD_STR("pad", "same"), RAD_STR("dtype", "bf16")});
        for (auto& value : target) if (rad_bf16_to_f32(value) < 0.f) value = 0;
    };
    for (int t = 0; t < frames; ++t) {
        for (std::size_t p = 0; p < grid; ++p) {
            auto* pixel = input.data() + p * packed;
            for (int dt = 0; dt < 4; ++dt) {
                const auto f = std::max(0, 4 * t + dt - (first ? 3 : 0));
                for (int dy = 0; dy < 8; ++dy)
                    for (int dx = 0; dx < 8; ++dx) {
                        const auto source = f * grid * 64 + (p / width * 8 + dy) * width * 8 + p % width * 8 + dx;
                        for (int c = 0; c < 3; ++c)
                            pixel[((c * 4 + dt) * 8 + dy) * 8 + dx] = clamped_rgb[rgb[3 * source + c]];
                    }
            }
            for (int c = 0; c < 16; ++c) pixel[768 + c] = clamp(latents[(c * frames + t) * grid + p]);
        }
        convolution(input, packed, weights.first, hidden);
        convolution(hidden, out, {weights.deepen, zero_bias}, std::span(result).subspan(t * grid * out, grid * out));
    }
    return result;
}

} // namespace flashvsr
