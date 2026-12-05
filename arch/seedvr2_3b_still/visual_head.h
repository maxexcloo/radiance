// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <arch/rad_arch.h>
#include <rad_plugin.h>

namespace seedvr2_visual_head {
using namespace rad::arch;

struct VisualHead {
    int64_t capacity;
    rad_buf input, work, packed, grid, velocity;
    rad_weight gain, scale, shift, weight, bias;
    rad_op norm, affine, modulate, add, project, unpack;
    int32_t shape[3];

    int declare(RadBuilder* b, int64_t patches, rad_buf hidden) {
        constexpr int dim = 2560;
        if (patches < 1 || patches > INT32_MAX / 4 || !hidden) return RAD_E_SHAPE;
        capacity = patches;
        input = hidden;
        auto mapped = [&](const char* name, std::initializer_list<int64_t> dims) -> rad_weight {
            return wcopy(b, name, name, RAD_BF16, dims, RAD_ACCESS_PER_REQUEST, grp_model().layer);
        };
        gain = mapped("dit.vid_out.norm", {dim});
        scale = mapped("dit.vid_out.scale", {dim});
        shift = mapped("dit.vid_out.shift", {1, dim});
        weight = mapped("dit.vid_out.weight", {64, dim});
        bias = mapped("dit.vid_out.bias", {64});
        work = decl_b(b, "dit.vid_out.modulated", RAD_BF16, {patches, dim});
        packed = decl_b(b, "dit.vid_out.packed", RAD_BF16, {patches, 64});
        grid = decl_b(b, "dit.vid_out.patch_grid", RAD_I32, {3}, RAD_BUF_PERSIST);
        velocity = decl_b(b, "dit.vid_sample", RAD_BF16, {4 * patches, 16});
        if (!gain || !scale || !shift || !weight || !bias || !work || !packed || !grid || !velocity)
            return RAD_E_INVAL;
        // PyTorch casts the scalar eps to the BF16 mean's dtype before adding it.
        const float eps = rad_bf16_to_f32(rad_f32_to_bf16(1e-5f));
        norm = rw(b, RAD_OP(b, "pixel_norm", RAD_PARAMS(RAD_RANGE("M", 1, patches), RAD_INT("n", dim),
                  RAD_F64("eps", eps), RAD_STR("form", "div"), RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS),
                  {input}, {work});
        affine = mulw_op(b, patches, dim, gain, work, work);
        modulate = mulw_op(b, patches, dim, scale, work, work);
        add = rw(b, RAD_OP(b, "table_add", RAD_PARAMS(RAD_RANGE("M", 1, patches), RAD_INT("n", dim),
                 RAD_INT("L", 1), RAD_STR("dtype", "bf16")), RAD_WEIGHTS(shift)), {work}, {work});
        project = gemm_bias_op(b, patches, 64, dim, weight, bias, work, packed);
        unpack = rw(b, RAD_OP(b, "d2s3d", RAD_PARAMS(RAD_RANGE("M", 1, patches), RAD_INT("C", 16),
                    RAD_INT("st", 1), RAD_INT("sh", 2), RAD_INT("sw", 2), RAD_STR("dtype", "bf16")),
                    RAD_NOWEIGHTS), {packed, grid}, {velocity});
        return norm && affine && modulate && add && project && unpack ? RAD_OK : RAD_E_NOKERNEL;
    }

    int issue(RadCtx* c, int patch_h, int patch_w, int frames = 1) {
        const int64_t plane = int64_t(patch_h) * patch_w;
        if (frames < 1 || patch_h < 1 || patch_w < 1 || plane > capacity / frames)
            return rad_step_fail(c, "SeedVR2 visual head requires a patch grid within capacity");
        const int64_t rows = frames * plane;
        shape[0] = frames;
        shape[1] = patch_h;
        shape[2] = patch_w;
        if (rad_memcpy_async(rad_buf_ptr(c, grid), shape, sizeof(shape), rad_stream(c)) < 0)
            return rad_step_fail(c, "SeedVR2 visual head grid upload failed");
        const auto x = brows(work, rows);
        RAD_ARCH_TRY(RAD_ISSUE_N(c, norm, rows, brows(input, rows), x));
        RAD_ARCH_TRY(RAD_ISSUE_N(c, affine, rows, x, RAD_W(gain), x));
        RAD_ARCH_TRY(RAD_ISSUE_N(c, modulate, rows, x, RAD_W(scale), x));
        RAD_ARCH_TRY(RAD_ISSUE_N(c, add, rows, x, RAD_W(shift), x));
        RAD_ARCH_TRY(RAD_ISSUE_N(c, project, rows, x, RAD_W(weight), RAD_W(bias), RAD_NONE, brows(packed, rows)));
        return RAD_ISSUE_N(c, unpack, rows, brows(packed, rows), RAD_B(grid), brows(velocity, rows * 4));
    }
};
} // namespace seedvr2_visual_head
