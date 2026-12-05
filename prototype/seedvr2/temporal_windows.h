// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace seedvr2 {

struct TemporalWindows {
    std::vector<int32_t> rows;                       // Packed visual row -> THW raster row.
    std::vector<std::array<int32_t, 3>> shapes;      // THW shapes; windows enumerate width, then height, then time.
    std::array<std::vector<int32_t>, 3> visual;      // Q/K positions in packed visual order.
    std::vector<int32_t> joint, cu, restore, text_cu;
    int32_t max_seqlen = 0;
};

namespace temporal_window_detail {

struct Axis {
    int32_t length, extent, first, count;

    Axis(int32_t length, int32_t span, bool shifted) : length(length), extent(std::min(length, span)) {
        // Clipping a half shift leaves floor(extent/2) rows at the leading edge.
        // At extent one the pinned algorithm discards an initial empty slice.
        first = shifted && extent < length ? std::max(1, extent / 2) : extent;
        count = 1 + (length - first + int64_t(extent) - 1) / extent;
    }

    int32_t edge(int32_t i) const {
        return i == 0 ? 0 : std::min<int64_t>(length, first + int64_t(i - 1) * extent);
    }

    int32_t longest() const { return std::max(first, std::min(extent, length - first)); }
};

inline int32_t spatial_extent(int32_t length, double scale) {
    // Python round() uses ties to even before division into three spatial windows.
    const double scaled = length * scale;
    const int32_t lower = static_cast<int32_t>(scaled);
    const double fraction = scaled - lower;
    const int32_t rounded = lower + (fraction > 0.5 || (fraction == 0.5 && lower % 2));
    return (rounded + 2) / 3;
}

} // namespace temporal_window_detail

// One 3B patch grid, after (1,2,2) patchification. An empty layout rejects the geometry.
// Pass the real text length, rotary table size and declared joint row capacity.
inline TemporalWindows temporal_windows(const std::array<int32_t, 3>& grid, bool shifted,
                                        int32_t text_rows, int32_t table_rows, int64_t joint_capacity) {
    using namespace temporal_window_detail;
    const auto [frames, height, width] = grid;
    if (frames < 1 || height < 1 || width < 1 || text_rows < 1 || table_rows < 1 ||
        joint_capacity < 1 || joint_capacity > INT32_MAX) return {};
    const int64_t plane = int64_t(height) * width;
    if (plane > joint_capacity / frames) return {};
    const int32_t rows = frames * plane;
    const double scale = std::sqrt(3600.0 / plane);
    const int32_t wh = spatial_extent(height, scale), ww = spatial_extent(width, scale);
    if (wh == 0 || ww == 0) return {};
    const Axis t(frames, (std::min(frames, 30) + 3) / 4, shifted);
    const Axis h(height, wh, shifted), w(width, ww, shifted);
    // get_freqs caps temporal lookup at 1024 positions and each spatial axis at 128.
    if (int64_t(text_rows) + t.longest() > std::min(table_rows, 1024) ||
        std::max(h.longest(), w.longest()) > std::min(table_rows, 128)) return {};
    const int32_t windows = t.count * h.count * w.count;
    const int64_t joint_rows = rows + int64_t(windows) * text_rows;
    if (joint_rows > joint_capacity) return {};

    TemporalWindows layout;
    layout.rows.reserve(rows);
    for (auto& axis : layout.visual) axis.reserve(rows);
    layout.shapes.reserve(windows);
    layout.joint.reserve(joint_rows);
    layout.restore.reserve(joint_rows);
    layout.cu.reserve(std::size_t(windows) + 1);
    layout.cu.push_back(0);
    for (int32_t j = 0; j <= text_rows; ++j) layout.text_cu.push_back(j * windows);

    for (int32_t iw = 0; iw < w.count; ++iw) {
        const int32_t x0 = w.edge(iw), dx = w.edge(iw + 1) - x0;
        for (int32_t ih = 0; ih < h.count; ++ih) {
            const int32_t y0 = h.edge(ih), dy = h.edge(ih + 1) - y0;
            for (int32_t it = 0; it < t.count; ++it) {
                const int32_t t0 = t.edge(it), dt = t.edge(it + 1) - t0;
                const int32_t window = layout.shapes.size();
                layout.shapes.push_back({dt, dy, dx});
                for (int32_t z = 0; z < dt; ++z)
                    for (int32_t y = 0; y < dy; ++y)
                        for (int32_t x = 0; x < dx; ++x) {
                            const int32_t raster = ((t0 + z) * height + y0 + y) * width + x0 + x;
                            layout.joint.push_back(layout.rows.size());
                            layout.rows.push_back(raster);
                            layout.restore.push_back(raster);
                            // MM-RoPE starts local video time after the text sequence.
                            layout.visual[0].push_back(text_rows + z);
                            layout.visual[1].push_back(y);
                            layout.visual[2].push_back(x);
                        }
                // gather_rows2 uses negative text indices; scatter then groups copies for seg_mean.
                for (int32_t j = 0; j < text_rows; ++j) {
                    layout.joint.push_back(-1 - j);
                    layout.restore.push_back(rows + layout.text_cu[j] + window);
                }
                layout.max_seqlen = std::max(layout.max_seqlen, dt * dy * dx + text_rows);
                layout.cu.push_back(layout.joint.size());
            }
        }
    }
    return layout;
}

} // namespace seedvr2
