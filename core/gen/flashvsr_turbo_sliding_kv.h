#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace flashvsr {

// Partitioned BF16 [2 frames, 8 rows, 8 columns, 128 channels] for one head.
inline constexpr int turbo_window_tokens = 2 * 8 * 8;
inline constexpr int turbo_head_dim = 128;
using TurboWindow = std::array<std::uint16_t, turbo_window_tokens * turbo_head_dim>;

// One Turbo sliding replacement layer, stream and head. Input order is
// [temporal window, spatial window row, spatial window column].
class TurboSlidingKV {
public:
    TurboSlidingKV(std::size_t rows, std::size_t cols) : rows_(rows), cols_(cols) {
        if (!rows || !cols || rows > std::numeric_limits<std::size_t>::max() / cols / 3)
            throw std::invalid_argument("invalid FlashVSR+ spatial window grid");
        history_k_.resize(rows * cols);
        history_v_.resize(rows * cols);
    }

    // Candidate views remain valid throughout process(), before cache eviction.
    // Key indices address [previous, current].
    template<class Process>
    void chunk(std::span<const TurboWindow> keys, std::span<const TurboWindow> values,
               Process&& process) {
        const std::size_t grid = rows_ * cols_;
        if (keys.size() != 2 * grid || values.size() != keys.size())
            throw std::invalid_argument("FlashVSR+ requires two complete temporal KV windows");

        auto candidates = [&](auto&& visit) {
            for (std::size_t q = 0; q < keys.size(); ++q) {
                const std::size_t row = q % grid / cols_, col = q % cols_;
                for (std::size_t t = 0; t < (has_history_ ? 3u : 2u); ++t) {
                    const bool cached = has_history_ && t == 0;
                    for (std::size_t y = row - (row > 0); y < std::min(rows_, row + 2); ++y) {
                        for (std::size_t x = col - (col > 0); x < std::min(cols_, col + 2); ++x) {
                            const std::size_t spatial = y * cols_ + x;
                            const std::size_t k = t * grid + spatial;
                            if (cached) {
                                visit(q, k, std::as_const(history_k_[spatial]),
                                      std::as_const(history_v_[spatial]));
                            } else {
                                const std::size_t current = has_history_ ? k - grid : k;
                                visit(q, k, keys[current], values[current]);
                            }
                        }
                    }
                }
            }
        };
        process((has_history_ ? 3 : 2) * grid, candidates);
        std::copy(keys.begin() + grid, keys.end(), history_k_.begin());
        std::copy(values.begin() + grid, values.end(), history_v_.begin());
        has_history_ = true;
    }

private:
    std::size_t rows_, cols_;
    std::vector<TurboWindow> history_k_, history_v_;
    bool has_history_ = false;
};

} // namespace flashvsr
