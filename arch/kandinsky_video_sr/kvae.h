// Batch-one KVAE encoder input in contiguous THWC order.
#pragma once

#include "rad_plugin.h"
#include <algorithm>
#include <span>
#include <type_traits>
#include <vector>

namespace kandinsky_video_sr {

struct KvaeConv {
    RadTensor weight, bias;
};

struct KvaeInputWeights {
    KvaeConv stem, conv1, conv2;
    RadTensor gamma1, gamma2;
};

template<class T>
class KvaeEncoderInput {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, uint16_t>);
    static constexpr auto dtype = std::is_same_v<T, float> ? RAD_F32 : RAD_BF16;
    int height, width;
    struct History { std::vector<T> rgb, conv1, conv2; } history;

    static RadTensor matrix(T* data, int64_t rows, int channels) {
        return {data, dtype, 2, {rows, channels}, {channels, 1}};
    }

    int convolve(RadLaunchFn op, KvaeConv w, int frames, int cin, std::span<T> input,
                 std::vector<T>& previous, std::span<T> output) {
        const int64_t plane = int64_t(height) * width;
        const int prefix = previous.empty() ? 0 : 2;
        std::vector<T> joined, scratch;
        if (prefix) {
            joined = previous;
            joined.insert(joined.end(), input.begin(), input.end());
            input = joined;
            scratch.resize((frames + prefix) * plane * 16);
        }
        int32_t geom[] = {frames + prefix, height, width};
        const int64_t rows = int64_t(geom[0]) * plane;
        RadTensor tensors[] = {matrix(input.data(), rows, cin), w.weight, w.bias, {geom, RAD_I32, 1, {3}, {1}},
                               {}, matrix(prefix ? scratch.data() : output.data(), rows, 16)};
        RadParam params[] = {RAD_INT("cin", cin), RAD_INT("cout", 16), RAD_INT("k", 3), RAD_INT("kt", 3),
                             RAD_STR("tpad", "causal")};
        RadArgs args{tensors, 6, params, 5};
        int rc = op(&args, nullptr);
        if (rc != RAD_OK) return rc;
        if (prefix) std::copy(scratch.begin() + prefix * plane * 16, scratch.end(), output.begin());
        // The first frame supplies missing time samples; all later chunks carry the last two inputs.
        previous.assign(input.end() - std::min(2, geom[0]) * plane * cin, input.end());
        if (geom[0] == 1) previous.insert(previous.end(), input.begin(), input.end());
        return RAD_OK;
    }

    static int norm_silu(RadLaunchFn op, RadTensor x, RadTensor gamma, RadTensor out) {
        RadTensor tensors[] = {x, gamma, out};
        RadParam params[] = {RAD_INT("n", 16), RAD_STR("act", "silu")};
        RadArgs args{tensors, 3, params, 2};
        return op(&args, nullptr);
    }

public:
    KvaeEncoderInput(int h, int w) : height(h), width(w) {}

    int run(RadLaunchFn conv3d, RadLaunchFn l2norm_chan, RadLaunchFn add, const KvaeInputWeights& weights,
            int frames, std::span<const float> video, std::span<T> stem, std::span<T> residual) {
        const int64_t rows = int64_t(frames) * height * width;
        if (frames < 1 || height < 1 || width < 1 || video.size() != size_t(rows) * 3 ||
            stem.size() != size_t(rows) * 16 || residual.size() != stem.size()) return RAD_E_SHAPE;
        std::vector<T> rgb(video.size()), normalized(stem.size()), branch(stem.size());
        std::transform(video.begin(), video.end(), rgb.begin(), [](float value) -> T {
            if constexpr (std::is_same_v<T, float>) return (value + 1.0f) * (127.5f / 128) - 1.0f;
            auto round = [](float x) { return rad_bf16_to_f32(rad_f32_to_bf16(x)); };
            return rad_f32_to_bf16(round(round(round(value) + 1.0f) * (127.5f / 128)) - 1.0f);
        });
        History next = history;
        int rc = convolve(conv3d, weights.stem, frames, 3, rgb, next.rgb, stem);
        if (rc != RAD_OK) return rc;
        auto x = matrix(stem.data(), rows, 16), norm = matrix(normalized.data(), rows, 16);
        auto y = matrix(branch.data(), rows, 16);
        rc = norm_silu(l2norm_chan, x, weights.gamma1, norm);
        if (rc != RAD_OK) return rc;
        rc = convolve(conv3d, weights.conv1, frames, 16, normalized, next.conv1, branch);
        if (rc != RAD_OK) return rc;
        rc = norm_silu(l2norm_chan, y, weights.gamma2, norm);
        if (rc != RAD_OK) return rc;
        rc = convolve(conv3d, weights.conv2, frames, 16, normalized, next.conv2, branch);
        if (rc != RAD_OK) return rc;
        RadTensor sum[] = {x, y, matrix(residual.data(), rows, 16)};
        RadParam n = RAD_INT("n", 16);
        RadArgs args{sum, 3, &n, 1};
        rc = add(&args, nullptr);
        if (rc == RAD_OK) history = std::move(next);
        return rc;
    }
};
}  // namespace kandinsky_video_sr
