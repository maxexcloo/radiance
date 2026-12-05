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

enum class TurboLayer { original, sliding };

// One Turbo attention layer, stream and head. Input order is
// [temporal window, spatial window row, spatial window column].
class TurboWindowKV {
public:
    TurboWindowKV(std::size_t rows, std::size_t cols, TurboLayer layer)
        : rows_(rows), cols_(cols), radius_(layer == TurboLayer::original ? 5 : 1),
          retain_(layer == TurboLayer::original ? 3 : 1) {
        if (!rows || !cols || rows > std::numeric_limits<std::size_t>::max() / cols / (retain_ + 2))
            throw std::invalid_argument("invalid FlashVSR+ spatial window grid");
        history_k_.resize(retain_ * rows * cols);
        history_v_.resize(retain_ * rows * cols);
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
                for (std::size_t t = 0; t < (history_grids_ + 2); ++t) {
                    const bool cached = t < history_grids_;
                    for (std::size_t y = row - std::min(row, radius_); y < std::min(rows_, row + radius_ + 1); ++y) {
                        for (std::size_t x = col - std::min(col, radius_); x < std::min(cols_, col + radius_ + 1); ++x) {
                            const std::size_t spatial = y * cols_ + x;
                            const std::size_t k = t * grid + spatial;
                            if (cached) {
                                visit(q, k, std::as_const(history_k_[k]),
                                      std::as_const(history_v_[k]));
                            } else {
                                const std::size_t current = k - history_grids_ * grid;
                                visit(q, k, keys[current], values[current]);
                            }
                        }
                    }
                }
            }
        };
        process((history_grids_ + 2) * grid, candidates);
        const auto keep = std::min(retain_, history_grids_ + 2);
        const auto old = keep > 2 ? keep - 2 : 0;
        auto retain = [&](auto& history, auto current) {
            if (old && old < history_grids_) {
                std::copy_n(history.begin() + (history_grids_ - old) * grid, old * grid, history.begin());
            }
            auto suffix = current.last((keep - old) * grid);
            std::copy(suffix.begin(), suffix.end(), history.begin() + old * grid);
        };
        retain(history_k_, keys);
        retain(history_v_, values);
        history_grids_ = keep;
    }

private:
    std::size_t rows_, cols_, radius_, retain_, history_grids_ = 0;
    std::vector<TurboWindow> history_k_, history_v_;
};

} // namespace flashvsr
