// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "block_weights.h"
#include "window_attention.h"

namespace seedvr2 {

struct ModulatedProjection {
    static constexpr int hidden = WindowAttentionRows::hidden;
    rad_weight scale, shift, projection;
    rad_buf work, output;
    rad_op norm, multiply, add, project;

    int declare(RadBuilder* b, const char* stream, int64_t capacity, rad_buf input,
                const char* output_name, int channels, BlockWeights& weights,
                const std::string& group, bool modulate = true) {
        using namespace rad::arch;
        Names names(stream);
        projection = weights.get(b, group + output_name + ".weight", {channels, hidden});
        work = decl_b(b, names.f("modulated"), RAD_BF16, {capacity, hidden});
        output = decl_b(b, names.f("%s", output_name), RAD_BF16, {capacity, channels});
        if (!projection || !work || !output) return RAD_E_INVAL;

        // The pinned CustomRMSNorm rounds the squares, mean, sqrt and division in BF16.
        norm = rw(b, RAD_OP(b, "pixel_norm", RAD_PARAMS(RAD_RANGE("M", 1, capacity),
                  RAD_INT("n", hidden), RAD_F64("eps", 1e-5), RAD_STR("form", "div"),
                  RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {input}, {work});
        multiply = add = RAD_NULL_HANDLE;
        if (modulate) {
            scale = weights.get(b, group + "scale", {hidden});
            shift = weights.get(b, group + "shift", {1, hidden});
            if (!scale || !shift) return RAD_E_INVAL;
            multiply = mulw_op(b, capacity, hidden, scale, work, work);
            add = rw(b, RAD_OP(b, "table_add", RAD_PARAMS(RAD_RANGE("M", 1, capacity),
                     RAD_INT("n", hidden), RAD_INT("L", 1), RAD_STR("dtype", "bf16")),
                     RAD_WEIGHTS(shift)), {work}, {work});
            if (!multiply || !add) return RAD_E_NOKERNEL;
        }
        project = gemm_op(b, capacity, channels, hidden, projection, work, output);
        return norm && project ? RAD_OK : RAD_E_NOKERNEL;
    }

    int step(RadCtx* c, rad_buf input, int64_t rows) const {
        using namespace rad::arch;
        const auto x = brows(work, rows);
        int status = RAD_ISSUE_N(c, norm, rows, brows(input, rows), x);
        if (status < 0) return status;
        if (multiply) {
            status = RAD_ISSUE_N(c, multiply, rows, x, RAD_W(scale), x);
            if (status < 0) return status;
            status = RAD_ISSUE_N(c, add, rows, x, RAD_W(shift), x);
            if (status < 0) return status;
        }
        return RAD_ISSUE_N(c, project, rows, x, RAD_W(projection), brows(output, rows));
    }
};

struct WindowQKV {
    ModulatedProjection vid, txt;
    WindowAttentionRows window;

    int declare(RadBuilder* b, const char* prefix, int64_t capacity, int64_t text_rows,
                rad_buf visual, rad_buf text, BlockWeights& vid_weights, BlockWeights& txt_weights,
                bool modulate_text = true) {
        using namespace rad::arch;
        constexpr int width = 3 * WindowAttentionRows::hidden;
        Names names(prefix);
        RAD_ARCH_TRY(vid.declare(b, names.f("vid"), capacity, visual, "qkv", width, vid_weights, ""));
        RAD_ARCH_TRY(txt.declare(b, names.f("txt"), text_rows, text, "qkv", width, txt_weights, "", modulate_text));
        window.indices = decl_b(b, names.f("indices"), RAD_I32, {capacity}, RAD_BUF_PERSIST);
        window.visual_qkv = vid.output;
        window.packed_qkv = decl_b(b, names.f("window_qkv"), RAD_BF16, {capacity, width});
        if (!window.indices || !window.packed_qkv) return RAD_E_INVAL;
        return window.declare_partition(b, capacity);
    }

    template<class Layout>
    int run(RadCtx* c, const Layout& layout, rad_buf visual, rad_buf text, int64_t text_rows) const {
        int status = vid.step(c, visual, layout.rows.size());
        if (status < 0) return status;
        status = txt.step(c, text, text_rows);
        if (status < 0) return status;
        return window.partition(c, layout);
    }
};

} // namespace seedvr2
