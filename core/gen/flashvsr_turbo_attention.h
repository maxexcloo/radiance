#pragma once

#include "flashvsr_turbo_sliding_kv.h"
#include "rad_plugin.h"

#include <cmath>
#include <functional>

namespace flashvsr {

struct TurboAttention {
    std::vector<std::vector<std::size_t>> selected;
    std::vector<TurboWindow> output;
};

namespace detail {
using Pooled = std::array<float, turbo_head_dim>;

inline Pooled pool(const TurboWindow& window) {
    Pooled mean{};
    for (int t = 0; t < turbo_window_tokens; ++t)
        for (int d = 0; d < turbo_head_dim; ++d)
            mean[d] += rad_bf16_to_f32(window[t * turbo_head_dim + d]);
    for (float& x : mean) x /= turbo_window_tokens;
    return mean;
}

struct Candidate {
    std::size_t index;
    float score;
};

inline void attend(const TurboWindow& query, const std::vector<std::size_t>& selected,
                   const std::vector<const TurboWindow*>& keys,
                   const std::vector<const TurboWindow*>& values, TurboWindow& output) {
    std::vector<float> logits(selected.size() * turbo_window_tokens);
    for (int t = 0; t < turbo_window_tokens; ++t) {
        Pooled q;
        for (int d = 0; d < turbo_head_dim; ++d)
            q[d] = rad_bf16_to_f32(query[t * turbo_head_dim + d]);

        std::size_t i = 0;
        for (auto k : selected) {
            for (int j = 0; j < turbo_window_tokens; ++j) {
                float dot = 0;
                for (int d = 0; d < turbo_head_dim; ++d)
                    dot += q[d] * rad_bf16_to_f32((*keys[k])[j * turbo_head_dim + d]);
                logits[i++] = dot / std::sqrt(float(turbo_head_dim));
            }
        }
        const float peak = *std::max_element(logits.begin(), logits.end());
        float sum = 0;
        for (float& x : logits) {
            x = std::exp(x - peak);
            sum += x;
        }
        Pooled weighted{};
        i = 0;
        for (auto k : selected) {
            for (int j = 0; j < turbo_window_tokens; ++j) {
                const float weight = logits[i++] / sum;
                for (int d = 0; d < turbo_head_dim; ++d)
                    weighted[d] += weight * rad_bf16_to_f32((*values[k])[j * turbo_head_dim + d]);
            }
        }
        for (int d = 0; d < turbo_head_dim; ++d)
            output[t * turbo_head_dim + d] = rad_f32_to_bf16(weighted[d]);
    }
}
} // namespace detail

// Partitioned post-RoPE Q/K and V for one Turbo sliding head. Both temporal
// windows in the current chunk compete in one draft group.
inline TurboAttention turbo_sliding_attention(TurboSlidingKV& stream,
        std::span<const TurboWindow> queries, std::span<const TurboWindow> keys,
        std::span<const TurboWindow> values) {
    if (queries.size() != keys.size())
        throw std::invalid_argument("FlashVSR+ query and key chunk sizes differ");
    TurboAttention result;
    stream.chunk(keys, values, [&](std::size_t key_count, auto candidates) {
        std::vector<detail::Pooled> mean_q, mean_k(key_count);
        for (const auto& q : queries) mean_q.push_back(detail::pool(q));
        std::vector<const TurboWindow*> k_views(key_count), v_views(key_count);
        std::vector<std::vector<detail::Candidate>> rows(queries.size());
        candidates([&](std::size_t q, std::size_t k, const auto& key, const auto& value) {
            if (!k_views[k]) {
                k_views[k] = &key;
                v_views[k] = &value;
                mean_k[k] = detail::pool(key);
            }
            float dot = 0;
            for (int d = 0; d < turbo_head_dim; ++d) dot += mean_q[q][d] * mean_k[k][d];
            rows[q].push_back({k, dot / std::sqrt(float(turbo_head_dim))});
        });

        std::vector<float> probabilities;
        for (auto& row : rows) {
            float peak = row.front().score;
            for (const auto& x : row) peak = std::max(peak, x.score);
            float sum = 0;
            for (const auto& x : row) sum += std::exp(x.score - peak);
            const float norm = peak + std::log(sum);
            for (auto& x : row) {
                x.score = std::exp(x.score - norm);
                probabilities.push_back(x.score);
            }
        }

        // Pinned topk = floor(2.5 * grid^2) - 1. Masked pairs are -inf
        // in the flattened group and need no storage.
        const double grid = queries.size() / 2;
        const double rank = std::floor(2.5 * grid * grid) - 1;
        float threshold = -std::numeric_limits<float>::infinity();
        if (rank < probabilities.size()) {
            auto cutoff = probabilities.begin() + static_cast<std::size_t>(rank);
            std::nth_element(probabilities.begin(), cutoff, probabilities.end(), std::greater<float>());
            threshold = *cutoff;
        }
        result.selected.resize(rows.size());
        result.output.resize(rows.size());
        for (std::size_t q = 0; q < rows.size(); ++q) {
            auto& selected = result.selected[q];
            for (const auto& x : rows[q])
                if (x.score > threshold) selected.push_back(x.index);
            if (selected.empty()) selected.push_back(rows[q].front().index);
            detail::attend(queries[q], selected, k_views, v_views, result.output[q]);
        }
    });
    return result;
}

} // namespace flashvsr
