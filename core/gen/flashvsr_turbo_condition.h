#pragma once

#include "flashvsr_turbo_host.h"

#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace flashvsr {

struct TurboConditionWeights {
    TurboProjection time_in, time_out, time_projection, text_in, text_out;
};

// Shared across all stream chunks at the Turbo scheduler's sole timestep.
struct TurboCondition {
    std::vector<uint16_t> time_embedding, modulation, text;
};

inline TurboCondition turbo_condition(RadLaunchFn gemm, RadLaunchFn silu,
                                      const TurboConditionWeights& weights, TurboBF16 context) {
    constexpr int width = 1536, text_dim = 4096;
    if (context.empty() || context.size() % text_dim || context.size() / text_dim > std::numeric_limits<int>::max())
        throw std::invalid_argument("invalid FlashVSR+ text context");
    const int rows = int(context.size() / text_dim);
    std::array<uint16_t, 256> frequency;
    for (int i = 0; i < 128; ++i) {
        const double angle = 1000.0 * std::pow(10000.0, -double(i) / 128);
        frequency[i] = rad_f32_to_bf16(float(std::cos(angle)));
        frequency[128 + i] = rad_f32_to_bf16(float(std::sin(angle)));
    }
    TurboCondition result;
    result.time_embedding.resize(width);
    result.modulation.resize(6 * width);
    std::array<uint16_t, width> hidden;
    turbo_project(gemm, weights.time_in, frequency, hidden, 1);
    launch_turbo_host(silu, {turbo_vector(hidden), turbo_vector(hidden)}, {});
    turbo_project(gemm, weights.time_out, hidden, result.time_embedding, 1);
    launch_turbo_host(silu, {turbo_vector(result.time_embedding), turbo_vector(hidden)}, {});
    turbo_project(gemm, weights.time_projection, hidden, result.modulation, 1);

    std::vector<uint16_t> text_hidden(std::size_t(rows) * width);
    result.text.resize(text_hidden.size());
    turbo_project(gemm, weights.text_in, context, text_hidden, rows, "gelu_tanh");
    turbo_project(gemm, weights.text_out, text_hidden, result.text, rows);
    return result;
}

} // namespace flashvsr
