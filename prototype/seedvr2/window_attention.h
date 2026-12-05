// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <arch/rad_arch.h>
#include "still_windows.h"

namespace seedvr2 {

// The block supplies its projected QKV and the visual output of joint attention.
// The caller keeps the tile's host layout alive until the stream completes.
struct WindowAttentionRows {
    rad_buf indices, visual_qkv, packed_qkv, packed_output, visual_output;
    rad_op gather, scatter;
    int64_t capacity;
    static constexpr int hidden = 20 * 128;

    int declare_partition(RadBuilder* b, int64_t max_rows) {
        using namespace rad::arch;
        capacity = max_rows;
        gather = rw(b, RAD_OP(b, "gather_rows", RAD_PARAMS(RAD_RANGE("M", 1, capacity),
                      RAD_INT("n", 3 * hidden), RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS),
                    {visual_qkv, indices}, {packed_qkv});
        return gather ? RAD_OK : RAD_E_NOKERNEL;
    }

    int declare(RadBuilder* b, int64_t max_rows) {
        using namespace rad::arch;
        RAD_ARCH_TRY(declare_partition(b, max_rows));
        scatter = rw(b, RAD_OP(b, "scatter_rows", RAD_PARAMS(RAD_RANGE("M", 1, capacity),
                       RAD_INT("n", hidden), RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS),
                     {packed_output, indices, visual_output}, {visual_output});
        return scatter ? RAD_OK : RAD_E_NOKERNEL;
    }

    template<class Layout>
    int partition(RadCtx* c, const Layout& layout) const {
        using namespace rad::arch;
        const int64_t rows = layout.rows.size();
        if (!rows || rows > capacity) return RAD_E_SHAPE;
        const int status = rad_memcpy_async(rad_buf_ptr(c, indices), layout.rows.data(),
                                            rows * sizeof(int32_t), rad_stream(c));
        if (status < 0) return status;
        return RAD_ISSUE_N(c, gather, rows, brows(visual_qkv, rows), brows(indices, rows),
                           brows(packed_qkv, rows));
    }

    int restore(RadCtx* c, const StillWindows& layout) const {
        using namespace rad::arch;
        const int64_t rows = layout.rows.size();
        if (!rows || rows > capacity) return RAD_E_SHAPE;
        return RAD_ISSUE_N(c, scatter, rows, brows(packed_output, rows), brows(indices, rows),
                           brows(visual_output, rows));
    }
};

} // namespace seedvr2
