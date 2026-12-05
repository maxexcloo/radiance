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

inline void turbo_decoder_conv(RadLaunchFn conv2d, int height, int channels, int out,
        const TurboProjection& weights, TurboBF16 input, std::span<uint16_t> output, int kernel = 3, int up = 1) {
    if (weights.weight.size() != std::size_t(out) * channels * kernel * kernel || weights.bias.size() != std::size_t(out))
        throw std::invalid_argument("invalid FlashVSR+ decoder convolution weights");
    launch_turbo_host(conv2d, {turbo_matrix(input, height), turbo_matrix(weights.weight, out), turbo_vector(weights.bias),
                              turbo_matrix(output, height * up)},
                      {RAD_INT("cin", channels), RAD_INT("cout", out), RAD_INT("k", kernel), RAD_INT("up", up),
                       RAD_INT("stride", 1), RAD_STR("pad", "same"), RAD_STR("dtype", "bf16")});
}

inline void turbo_decoder_relu(std::span<uint16_t> values) {
    for (auto& v : values) if (rad_bf16_to_f32(v) < 0.f) v = 0;
}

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
    if (rgb.size() != grid * 64 * 3 * rgb_frames || latents.size() != grid * frames * 16)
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
        turbo_decoder_conv(conv2d, height, packed, out, weights.first, input, hidden);
        turbo_decoder_relu(hidden);
        auto frame = std::span(result).subspan(t * grid * out, grid * out);
        turbo_decoder_conv(conv2d, height, out, out, {weights.deepen, zero_bias}, hidden, frame);
        turbo_decoder_relu(frame);
    }
    return result;
}

// decoder.5, .6 and .7 each retain one input frame at the stem resolution.
class TurboDecoderFirstGroup {
public:
    using MemWeights = std::array<TurboProjection, 3>; // conv.0, conv.2, conv.4

    TurboDecoderFirstGroup(int height, int width) : height_(height), width_(width) {
        if (height < 1 || width < 1 ||
            std::size_t(height) > std::numeric_limits<std::size_t>::max() / width / (4 * 512 * sizeof(uint16_t)))
            throw std::invalid_argument("invalid FlashVSR+ decoder feature grid");
    }

    // In-place on the owned THWC chunk. Commit all three carries only after the group succeeds.
    std::vector<uint16_t> chunk(RadLaunchFn conv2d, const std::array<MemWeights, 3>& weights,
                                int frames, std::vector<uint16_t> features) {
        constexpr int channels = 512;
        const auto grid = std::size_t(height_) * width_, plane = grid * channels;
        if (frames < 1 || frames > 4 || features.size() != frames * plane)
            throw std::invalid_argument("invalid FlashVSR+ decoder feature chunk");
        std::vector<uint16_t> pair(2 * plane), a(plane), b(plane);
        std::array<std::vector<uint16_t>, 3> next;
        for (std::size_t layer = 0; layer < weights.size(); ++layer) {
            next[layer].resize(plane);
            TurboBF16 past = past_[layer].empty() ? TurboBF16(next[layer]) : TurboBF16(past_[layer]);
            const auto& w = weights[layer];
            for (int t = 0; t < frames; ++t) {
                auto x = std::span(features).subspan(t * plane, plane);
                for (std::size_t p = 0; p < grid; ++p) {
                    auto* dst = pair.data() + p * 2 * channels;
                    std::copy_n(x.data() + p * channels, channels, dst);
                    std::copy_n(past.data() + p * channels, channels, dst + channels);
                }
                std::copy(x.begin(), x.end(), next[layer].begin());
                past = next[layer];
                turbo_decoder_conv(conv2d, height_, 2 * channels, channels, w[0], pair, a);
                turbo_decoder_relu(a);
                turbo_decoder_conv(conv2d, height_, channels, channels, w[1], a, b);
                turbo_decoder_relu(b);
                turbo_decoder_conv(conv2d, height_, channels, channels, w[2], b, a);
                for (std::size_t j = 0; j < plane; ++j)
                    x[j] = rad_f32_to_bf16(rad_bf16_to_f32(x[j]) + rad_bf16_to_f32(a[j]));
                turbo_decoder_relu(x);
            }
        }
        past_.swap(next);
        return features;
    }

private:
    int height_, width_;
    std::array<std::vector<uint16_t>, 3> past_;
};

// decoder.8 nearest-neighbour x2 and decoder.9 stride-one TGrow are a single
// upsampled 1x1 convolution. decoder.10 maps 512 channels to 256 without activation.
inline std::vector<uint16_t> turbo_decoder_first_resize(RadLaunchFn conv2d, TurboBF16 grow,
        TurboBF16 project, int height, int width, int frames, TurboBF16 features) {
    if (frames < 1 || frames > 4 || height < 1 || width < 1 || height > std::numeric_limits<int>::max() / 2 ||
        std::size_t(height) > std::numeric_limits<std::size_t>::max() / width / (4 * 4 * 512 * sizeof(uint16_t)))
        throw std::invalid_argument("invalid FlashVSR+ decoder resize grid");
    const auto grid = std::size_t(height) * width;
    if (features.size() != frames * grid * 512) throw std::invalid_argument("invalid FlashVSR+ decoder resize features");
    std::array<uint16_t, 512> zeros{};
    std::vector<uint16_t> grown(4 * grid * 512), output(frames * 4 * grid * 256);
    for (int t = 0; t < frames; ++t) {
        const auto x = features.subspan(t * grid * 512, grid * 512);
        auto y = std::span(output).subspan(t * 4 * grid * 256, 4 * grid * 256);
        turbo_decoder_conv(conv2d, height, 512, 512, {grow, zeros}, x, grown, 1, 2);
        turbo_decoder_conv(conv2d, 2 * height, 512, 256, {project, TurboBF16(zeros).first(256)}, grown, y);
    }
    return output;
}

} // namespace flashvsr
