// Batch-one KVAE encoder input in contiguous THWC order.
#pragma once

#include "rad_plugin.h"
#include <algorithm>
#include <array>
#include <span>
#include <type_traits>
#include <vector>

namespace kandinsky_video_sr {

struct KvaeConv {
    RadTensor weight, bias;
};

struct KvaeResidualWeights {
    KvaeConv conv1, conv2;
    RadTensor gamma1, gamma2;
    KvaeConv shortcut{};
};

struct KvaeLevelWeights {
    KvaeConv stem;
    std::array<KvaeResidualWeights, 2> blocks;
    KvaeConv spatial, linear;
};

struct KvaeOps {
    RadLaunchFn conv3d, l2norm_chan, add, conv2d, s2d_avg_add;
};

template<class T>
class KvaeEncoderLevel {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, uint16_t>);
    static constexpr auto dtype = std::is_same_v<T, float> ? RAD_F32 : RAD_BF16;
    int height, width;
    struct BlockHistory { std::vector<T> conv1, conv2; };
    struct History { std::vector<T> rgb; std::array<BlockHistory, 2> blocks; } history;

    static RadTensor matrix(T* data, int64_t rows, int channels) {
        return {data, dtype, 2, {rows, channels}, {channels, 1}};
    }

    int convolve(RadLaunchFn op, KvaeConv w, int frames, std::span<T> input,
                 std::vector<T>& previous, std::span<T> output) {
        const int64_t plane = int64_t(height) * width;
        const int cout = w.weight.shape[0], cin = w.weight.shape[1];
        const int prefix = previous.empty() ? 0 : 2;
        std::vector<T> joined, scratch;
        if (prefix) {
            joined = previous;
            joined.insert(joined.end(), input.begin(), input.end());
            input = joined;
            scratch.resize((frames + prefix) * plane * cout);
        }
        int32_t geom[] = {frames + prefix, height, width};
        const int64_t rows = int64_t(geom[0]) * plane;
        RadTensor tensors[] = {matrix(input.data(), rows, cin), w.weight, w.bias, {geom, RAD_I32, 1, {3}, {1}},
                               {}, matrix(prefix ? scratch.data() : output.data(), rows, cout)};
        RadParam params[] = {RAD_INT("cin", cin), RAD_INT("cout", cout), RAD_INT("k", 3), RAD_INT("kt", 3),
                             RAD_STR("tpad", "causal")};
        RadArgs args{tensors, 6, params, 5};
        int rc = op(&args, nullptr);
        if (rc != RAD_OK) return rc;
        if (prefix) std::copy(scratch.begin() + prefix * plane * cout, scratch.end(), output.begin());
        // The first frame supplies missing time samples; all later chunks carry the last two inputs.
        previous.assign(input.end() - std::min(2, geom[0]) * plane * cin, input.end());
        if (geom[0] == 1) previous.insert(previous.end(), input.begin(), input.end());
        return RAD_OK;
    }

    static int norm_silu(RadLaunchFn op, RadTensor x, RadTensor gamma, RadTensor out) {
        RadTensor tensors[] = {x, gamma, out};
        RadParam params[] = {RAD_INT("n", x.shape[1]), RAD_STR("act", "silu")};
        RadArgs args{tensors, 3, params, 2};
        return op(&args, nullptr);
    }

    int residual(const KvaeOps& ops, const KvaeResidualWeights& weights, BlockHistory& carry,
                 int frames, std::span<T> input, std::span<T> output) {
        const int cin = weights.conv1.weight.shape[1], cout = weights.conv2.weight.shape[0];
        const int64_t rows = int64_t(frames) * height * width;
        if (input.size() != size_t(rows) * cin || output.size() != size_t(rows) * cout ||
            (cin != cout && !weights.shortcut.weight.data)) return RAD_E_SHAPE;
        std::vector<T> normalized(std::max(input.size(), output.size())), branch(output.size());
        auto x = matrix(input.data(), rows, cin), norm = matrix(normalized.data(), rows, cin);
        auto y = matrix(branch.data(), rows, cout), out = matrix(output.data(), rows, cout);
        int rc = norm_silu(ops.l2norm_chan, x, weights.gamma1, norm);
        if (rc != RAD_OK) return rc;
        rc = convolve(ops.conv3d, weights.conv1, frames, std::span(normalized).first(input.size()), carry.conv1, branch);
        if (rc != RAD_OK) return rc;
        norm = matrix(normalized.data(), rows, cout);
        rc = norm_silu(ops.l2norm_chan, y, weights.gamma2, norm);
        if (rc != RAD_OK) return rc;
        rc = convolve(ops.conv3d, weights.conv2, frames, std::span(normalized).first(output.size()), carry.conv2, branch);
        if (rc != RAD_OK) return rc;
        if (weights.shortcut.weight.data) {
            int32_t geom[] = {frames, height, width};
            RadTensor tensors[] = {x, weights.shortcut.weight, weights.shortcut.bias, {geom, RAD_I32, 1, {3}, {1}}, {}, out};
            RadParam params[] = {RAD_INT("cin", cin), RAD_INT("cout", cout), RAD_INT("kt", 1), RAD_INT("k", 1)};
            RadArgs projection{tensors, 6, params, 4};
            rc = ops.conv3d(&projection, nullptr);
            if (rc != RAD_OK) return rc;
            x = out;
        }
        RadTensor sum[] = {x, y, out};
        RadParam n = RAD_INT("n", cout);
        RadArgs args{sum, 3, &n, 1};
        return ops.add(&args, nullptr);
    }

    int downsample(const KvaeOps& ops, const KvaeLevelWeights& w, int frames,
                   std::span<T> input, std::span<T> output) {
        const int cin = w.spatial.weight.shape[1], cout = w.spatial.weight.shape[0];
        const size_t in_frame = size_t(height) * width * cin, out_frame = size_t(height / 2) * (width / 2) * cout;
        std::vector<T> mixed(out_frame);
        RadParam spatial[] = {RAD_INT("cin", cin), RAD_INT("cout", cout), RAD_INT("k", 3),
                              RAD_INT("stride", 2), RAD_STR("pad", "same")};
        RadParam shortcut[] = {RAD_INT("cin", cin), RAD_INT("cout", cout)};
        RadParam linear[] = {RAD_INT("cin", cout), RAD_INT("cout", cout), RAD_INT("k", 1)};
        for (int f = 0; f < frames; ++f) {
            auto x = matrix(input.data() + f * in_frame, height, width * cin);
            auto y = matrix(mixed.data(), height / 2, width / 2 * cout);
            RadTensor taps[] = {x, w.spatial.weight, w.spatial.bias, y};
            RadArgs conv{taps, 4, spatial, 5};
            int rc = ops.conv2d(&conv, nullptr);
            if (rc != RAD_OK) return rc;
            // PixelUnshuffle groups (channel, dy, dx); adjacent dx samples form each pair.
            RadTensor pair[] = {x, y};
            RadArgs average{pair, 2, shortcut, 2};
            rc = ops.s2d_avg_add(&average, nullptr);
            if (rc != RAD_OK) return rc;
            RadTensor proj[] = {y, w.linear.weight, w.linear.bias,
                                matrix(output.data() + f * out_frame, height / 2, width / 2 * cout)};
            RadArgs project{proj, 4, linear, 3};
            rc = ops.conv2d(&project, nullptr);
            if (rc != RAD_OK) return rc;
        }
        return RAD_OK;
    }

public:
    KvaeEncoderLevel(int h, int w) : height(h), width(w) {}

    int run_blocks(const KvaeOps& ops, const std::array<KvaeResidualWeights, 2>& blocks, int frames,
                   std::span<T> input, std::span<T> first, std::span<T> second) {
        if (frames < 1 || height < 1 || width < 1) return RAD_E_SHAPE;
        auto next = history.blocks;
        int rc = residual(ops, blocks[0], next[0], frames, input, first);
        if (rc != RAD_OK) return rc;
        rc = residual(ops, blocks[1], next[1], frames, first, second);
        if (rc == RAD_OK) history.blocks = std::move(next);
        return rc;
    }

    int run_level0(const KvaeOps& ops, const KvaeLevelWeights& weights,
            int frames, std::span<const float> video, std::span<T> stem, std::span<T> first,
            std::span<T> second, std::span<T> down) {
        const int64_t rows = int64_t(frames) * height * width;
        if (frames < 1 || height < 1 || width < 1 || video.size() != size_t(rows) * 3 ||
            stem.size() != size_t(rows) * 16 || first.size() != stem.size() || second.size() != stem.size() ||
            height % 2 || width % 2 || down.size() != size_t(rows / 4) * 32) return RAD_E_SHAPE;
        std::vector<T> rgb(video.size());
        std::transform(video.begin(), video.end(), rgb.begin(), [](float value) -> T {
            if constexpr (std::is_same_v<T, float>) return (value + 1.0f) * (127.5f / 128) - 1.0f;
            auto round = [](float x) { return rad_bf16_to_f32(rad_f32_to_bf16(x)); };
            return rad_f32_to_bf16(round(round(round(value) + 1.0f) * (127.5f / 128)) - 1.0f);
        });
        History next = history;
        int rc = convolve(ops.conv3d, weights.stem, frames, rgb, next.rgb, stem);
        if (rc != RAD_OK) return rc;
        rc = residual(ops, weights.blocks[0], next.blocks[0], frames, stem, first);
        if (rc != RAD_OK) return rc;
        rc = residual(ops, weights.blocks[1], next.blocks[1], frames, first, second);
        if (rc != RAD_OK) return rc;
        rc = downsample(ops, weights, frames, second, down);
        if (rc == RAD_OK) history = std::move(next);
        return rc;
    }
};
}  // namespace kandinsky_video_sr
