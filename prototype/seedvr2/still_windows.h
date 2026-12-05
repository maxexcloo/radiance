// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace seedvr2 {

struct StillWindows {
    // gather_rows(visual QKV, rows) enters window order. scatter_rows(attended visual, rows)
    // restores raster order. Each THW shape starts a separate local MM-RoPE coordinate grid.
    std::vector<int32_t> rows;
    std::vector<std::array<int32_t, 3>> shapes;
};

// Input is the patch grid (16 RGB pixels per axis per patch), one frame per still.
// Matches 3B window.py at numz/ComfyUI-SeedVR2_VideoUpscaler f7362118d67d.
inline StillWindows still_windows(int height, int width, bool shifted) {
    StillWindows layout;
    const int64_t count = int64_t(height) * width;
    if (height < 1 || width < 1 || count > INT32_MAX) return layout;

    const double scale = std::sqrt(3600.0 / count);
    const auto extent = [scale](int length) {
        // Python round() breaks ties to even before division into three windows.
        const double resized = length * scale;
        const int lower = static_cast<int>(resized);
        const double fraction = resized - lower;
        const int rounded = lower + (fraction > 0.5 || (fraction == 0.5 && lower % 2));
        return (rounded + 2) / 3;
    };
    const int wh = extent(height), ww = extent(width);
    if (!wh || !ww) return layout;

    // The shifted grid clips at image edges. An odd extent puts the smaller half first.
    const auto first = [shifted](int span, int length) {
        return shifted && span < length && span > 1 ? span / 2 : span;
    };
    layout.rows.reserve(count);
    for (int64_t x = 0, x1; x < width; x = x1) {
        x1 = std::min<int64_t>(width, x + (x ? ww : first(ww, width)));
        for (int64_t y = 0, y1; y < height; y = y1) {
            y1 = std::min<int64_t>(height, y + (y ? wh : first(wh, height)));
            layout.shapes.push_back({1, int32_t(y1 - y), int32_t(x1 - x)});
            for (int64_t iy = y; iy < y1; ++iy)
                for (int64_t ix = x; ix < x1; ++ix)
                    layout.rows.push_back(int32_t(iy * width + ix));
        }
    }
    return layout;
}

} // namespace seedvr2
