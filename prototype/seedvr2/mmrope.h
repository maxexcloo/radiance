// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <arch/rad_arch.h>
#include "still_windows.h"

namespace seedvr2 {

// A gathered visual stream or the unreplicated positive text, in [row, Q/K/V, head, lane] order.
struct RotaryStream {
    static constexpr int heads = 20, lanes = 128, qk = 2 * heads * lanes;
    rad_buf qkv, work;
    rad_weight gain;
    rad_op extract, norm, scale, rotate[3], store;

    int declare(RadBuilder* b, const char* prefix, int64_t capacity, rad_buf source,
                rad_buf table, const std::array<rad_buf, 3>& positions) {
        using namespace rad::arch;
        Names names(prefix);
        qkv = source;
        const char* name = names.f("qk_gain");
        RAD_ARCH_TRY(map_copy(b, name, name));
        gain = decl_w(b, name, RAD_BF16, {qk}, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, grp_model());
        work = decl_b(b, names.f("qk"), RAD_BF16, {capacity, qk});
        if (!qkv || !work || !gain) return RAD_E_INVAL;
        extract = cast_op(b, capacity, qk, "bf16", "bf16", qkv, work);
        norm = rw(b, RAD_OP(b, "pixel_norm", RAD_PARAMS(RAD_RANGE("M", 1, capacity * 2 * heads),
                  RAD_INT("n", lanes), RAD_F64("eps", 1e-5), RAD_STR("form", "div"),
                  RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {work}, {work});
        scale = mulw_op(b, capacity, qk, gain, work, work);
        for (int axis = 0; axis < 3; ++axis) {
            rotate[axis] = rw(b, RAD_OP(b, "ds41_rope_rows", RAD_PARAMS(RAD_RANGE("M", 1, capacity),
                              RAD_INT("n_head", 2 * heads), RAD_INT("head_dim", lanes),
                              RAD_INT("rot", 42), RAD_INT("off", axis * 42), RAD_STR("mode", "gptj"),
                              RAD_INT("inverse", 0), RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS),
                              {work, table, positions[axis]}, {work});
            if (!rotate[axis]) return RAD_E_NOKERNEL;
        }
        store = cast_op(b, capacity, qk, "bf16", "bf16", work, qkv);
        return extract && norm && scale && store ? RAD_OK : RAD_E_NOKERNEL;
    }

    int step(RadCtx* c, int64_t rows, rad_buf table, const std::array<rad_buf, 3>& positions) const {
        using namespace rad::arch;
        const auto x = brows(work, rows), columns = bcol(qkv, 0, qk, rows);
        int status = RAD_ISSUE_N(c, extract, rows, columns, x);
        if (status < 0) return status;
        status = RAD_ISSUE_N(c, norm, rows * 2 * heads, x, x);
        if (status < 0) return status;
        status = RAD_ISSUE_N(c, scale, rows, x, RAD_W(gain), x);
        if (status < 0) return status;
        for (int axis = 0; axis < 3; ++axis) {
            status = RAD_ISSUE_N(c, rotate[axis], rows, x, RAD_B(table), brows(positions[axis], rows));
            if (status < 0) return status;
        }
        return RAD_ISSUE_N(c, store, rows, x, columns);
    }
};

// Text positions are identical in every window. The joint gather repeats their rotated rows.
struct WindowRotaryLayout {
    static constexpr int text_rows = 58, table_rows = 128;
    std::array<std::vector<int32_t>, 3> visual;
    std::vector<int32_t> joint, restore, cu;
    std::array<int32_t, text_rows + 1> text_cu;

    bool set(const StillWindows& layout, int64_t joint_capacity) {
        int64_t rows = layout.rows.size();
        if (!rows || rows + int64_t(layout.shapes.size()) * text_rows > joint_capacity) return false;
        for (auto& axis : visual) axis.clear();
        joint.clear();
        restore.clear();
        const int32_t count = static_cast<int32_t>(layout.shapes.size());
        for (int j = 0; j <= text_rows; ++j) text_cu[j] = j * count;
        cu.assign(1, 0);
        int32_t row = 0;
        for (auto [frames, height, width] : layout.shapes) {
            if (frames != 1 || height < 1 || width < 1 || height > table_rows || width > table_rows ||
                int64_t(height) * width > rows - row) return false;
            for (int y = 0; y < height; ++y)
                for (int x = 0; x < width; ++x) {
                    visual[0].push_back(text_rows);
                    visual[1].push_back(y);
                    visual[2].push_back(x);
                    restore.push_back(layout.rows[row]);
                    joint.push_back(row++);
                }
            // Visual destinations are raster rows. Repeated text is grouped by token for its mean.
            const int32_t window = static_cast<int32_t>(cu.size() - 1);
            for (int j = 0; j < text_rows; ++j) {
                joint.push_back(-1 - j);
                restore.push_back(static_cast<int32_t>(rows) + text_cu[j] + window);
            }
            cu.push_back(static_cast<int32_t>(joint.size()));
        }
        return row == rows;
    }
};

} // namespace seedvr2
