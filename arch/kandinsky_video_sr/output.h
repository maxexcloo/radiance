// Host DX head for the released 1 x 1 x 1 patch projection.
#pragma once

#include "block.h"

namespace kandinsky_video_sr {

struct DxWeights {
    RadTensor modulation, modulation_bias, projection, projection_bias;
};

inline int project_dx(const BlockOps& ops, RadLaunchFn scatter_rows, NablaGrid& grid, const DxWeights& weights,
                      float* time_embedding, RadTensor packed, RadTensor output) {
    constexpr int width = 1792, time = 512, dx = 640;
    const int64_t n = grid.gather.size();
    const int height = grid.rows * grid.side, cols = grid.cols * grid.side;
    if (packed.rank != 2 || packed.dtype != RAD_BF16 || packed.shape[0] != n || packed.shape[1] != width ||
        output.rank != 5 || output.dtype != RAD_BF16 || output.shape[0] != 1 || output.shape[1] != grid.frames ||
        output.shape[2] != height || output.shape[3] != cols || output.shape[4] != dx ||
        !rad_tensor_is_contiguous(&output)) return RAD_E_SHAPE;

    // The final "modulation" module is retained in FP32 by the pinned loader.
    float activated[time], params[2 * width];
    RadTensor temb{time_embedding, RAD_F32, 2, {1, time}, {time, 1}};
    RadTensor cond{activated, RAD_F32, 2, {1, time}, {time, 1}};
    RadTensor affine{params, RAD_F32, 2, {1, 2 * width}, {2 * width, 1}};
    int rc = block_launch(ops.silu, {temb, cond});
    if (rc != RAD_OK) return rc;
    rc = project_linear(ops.head.gemm_nt_bias, weights.modulation, weights.modulation_bias, cond, affine);
    if (rc != RAD_OK) return rc;

    std::vector<uint16_t> buffer(n * width);
    RadTensor raster{buffer.data(), RAD_BF16, 2, {n, width}, {width, 1}};
    RadTensor indices{grid.gather.data(), RAD_I32, 1, {n}, {1}};
    rc = block_launch(scatter_rows, {packed, indices, raster});
    if (rc != RAD_OK) return rc;
    for (int i = width; i < 2 * width; ++i) params[i] += 1.0f;
    RadTensor scale{params + width, RAD_F32, 1, {width}, {1}}, shift{params, RAD_F32, 1, {width}, {1}};
    rc = block_launch(ops.layernorm, {raster, scale, shift, raster}, {RAD_INT("n", width), RAD_F64("eps", 1e-5)});
    if (rc != RAD_OK) return rc;
    // Unit patches make the upstream unpatchify a contiguous [1,T,H,W,640] view.
    RadTensor flat{output.data, RAD_BF16, 2, {n, dx}, {dx, 1}};
    return project_linear(ops.head.gemm_nt_bias, weights.projection, weights.projection_bias, raster, flat);
}

}  // namespace kandinsky_video_sr
