// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <arch/rad_arch.h>

namespace seedvr2_patch_input {
using namespace rad::arch;

constexpr int latent_channels = 16, channels = 2 * latent_channels + 1;
constexpr int patch = 4 * channels, hidden = 2560;
constexpr int vae_stride = 8, patch_pixels = 2 * vae_stride;

struct Projection {
    int64_t capacity;
    rad_buf noise, encoded, latent, grid, packed, output;
    int32_t host_grid[3];
    rad_weight weight, bias;
    rad_op copy_noise, copy_encoded, mask, pack, project;
};
static Projection models[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadBuildCtx* ctx, rad_buf encoded) {
    const int slot = rad_build_slot(ctx);
    if (ctx->world_size != 1 || ctx->rank || slot < 0 || slot >= RAD_MAX_SLOTS)
        return RAD_E_INVAL;
    const int64_t rows = ctx->max_tok;
    if (rows < 1 || rows > INT32_MAX / 4) return RAD_E_SHAPE;
    Projection& m = models[slot];
    m.capacity = rows;
    m.noise = decl_b(b, "dit.x_t", RAD_BF16, {4 * rows, latent_channels}, RAD_BUF_PERSIST);
    m.encoded = encoded ? encoded : decl_b(b, "dit.encoded_lq", RAD_BF16, {4 * rows, latent_channels}, RAD_BUF_PERSIST);
    m.latent = decl_b(b, "dit.input_latent", RAD_BF16, {4 * rows, channels});
    m.grid = decl_b(b, "dit.latent_grid", RAD_I32, {3}, RAD_BUF_PERSIST);
    m.packed = decl_b(b, "dit.input_patches", RAD_BF16, {rows, patch});
    m.output = decl_b(b, "dit.hidden", RAD_BF16, {rows, hidden});
    if (!m.noise || !m.encoded || !m.latent || !m.grid || !m.packed || !m.output) return RAD_E_INVAL;

    constexpr auto weight = "dit.input_projection.weight", bias = "dit.input_projection.bias";
    RAD_ARCH_TRY(map_copy(b, weight, weight));
    RAD_ARCH_TRY(map_copy(b, bias, bias));
    m.weight = decl_w(b, weight, RAD_BF16, {hidden, patch}, RAD_ACCESS_PER_REQUEST,
                      RAD_SHARD_NONE, grp_model());
    m.bias = decl_w(b, bias, RAD_BF16, {hidden}, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, grp_model());
    if (!m.weight || !m.bias) return RAD_E_INVAL;

    m.copy_noise = cast_op(b, 4 * rows, latent_channels, "bf16", "bf16", m.noise, m.latent);
    m.copy_encoded = cast_op(b, 4 * rows, latent_channels, "bf16", "bf16", m.encoded, m.latent);
    m.mask = rw(b, RAD_OP(b, "fill", RAD_PARAMS(RAD_RANGE("M", 1, 4 * rows), RAD_INT("n", 1),
                          RAD_STR("dtype", "bf16"), RAD_F64("value", 1.0)), RAD_NOWEIGHTS),
                {}, {m.latent});
    m.pack = rw(b, RAD_OP(b, "s2d3d", RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("C", channels),
                          RAD_INT("st", 1), RAD_INT("sh", 2), RAD_INT("sw", 2),
                          RAD_STR("mode", "copy"), RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS),
                {m.latent, m.grid}, {m.packed});
    m.project = rw(b, RAD_OP(b, "gemm_nt_bias", RAD_PARAMS(RAD_RANGE("M", 1, rows),
                             RAD_INT("N", hidden), RAD_INT("K", patch), RAD_STR("dtype", "bf16")),
                             RAD_WEIGHTS(m.weight, m.bias)), {m.packed}, {m.output});
    return m.copy_noise && m.copy_encoded && m.mask && m.pack && m.project ? RAD_OK : RAD_E_NOKERNEL;
}

static int validate(RadCtx* c, const RadBatch* batch) {
    auto& m = models[rad_slot(c)];
    const int64_t rows = batch->n_tok;
    if (batch->gen != RAD_GEN_PASS_DENOISE || rows < 1 || rows > m.capacity) {
        return rad_step_fail(c, "SeedVR2 input projection requires a denoise pass within its patch capacity");
    }
    const auto* tile = batch->gen_b;
    if (!tile || tile->dec_height <= 0 || tile->dec_width <= 0 ||
        tile->dec_height % patch_pixels || tile->dec_width % patch_pixels ||
        int64_t(tile->dec_height / patch_pixels) * (tile->dec_width / patch_pixels) != rows) {
        return rad_step_fail(c, "SeedVR2 requires an aligned still tile matching its patch count");
    }
    return RAD_OK;
}

static int project_volume(RadCtx* c, int frames, int h, int w) {
    auto& m = models[rad_slot(c)];
    if (frames < 1 || h < 2 || w < 2 || h % 2 || w % 2 ||
        int64_t(h / 2) * (w / 2) > m.capacity / frames)
        return rad_step_fail(c, "SeedVR2 conditioner requires an even latent grid within patch capacity");
    const int64_t rows = int64_t(frames) * (h / 2) * (w / 2);
    m.host_grid[0] = frames;
    m.host_grid[1] = h;
    m.host_grid[2] = w;
    if (rad_memcpy_async(rad_buf_ptr(c, m.grid), m.host_grid, sizeof(m.host_grid), rad_stream(c)) < 0) {
        return rad_step_fail(c, "SeedVR2 latent grid upload failed");
    }

    // SR uses [x_t, scaled low-quality VAE latent, 1] at every voxel (T,H,W raster order).
    const int64_t voxels = 4 * rows;
    RAD_ARCH_TRY(RAD_ISSUE_N(c, m.copy_noise, voxels, brows(m.noise, voxels),
                    bcol(m.latent, 0, latent_channels, voxels)));
    RAD_ARCH_TRY(RAD_ISSUE_N(c, m.copy_encoded, voxels, brows(m.encoded, voxels),
                    bcol(m.latent, latent_channels, latent_channels, voxels)));
    RAD_ARCH_TRY(RAD_ISSUE_N(c, m.mask, voxels, bcol(m.latent, 2 * latent_channels, 1, voxels)));
    RAD_ARCH_TRY(RAD_ISSUE_N(c, m.pack, rows, brows(m.latent, 4 * rows), RAD_B(m.grid),
                    brows(m.packed, rows)));
    return RAD_ISSUE_N(c, m.project, rows, brows(m.packed, rows), RAD_W(m.weight), RAD_W(m.bias),
                RAD_NONE, brows(m.output, rows));
}

static int project(RadCtx* c, const RadBatch* batch) {
    RAD_ARCH_TRY(validate(c, batch));
    const auto* tile = batch->gen_b;
    return project_volume(c, 1, tile->dec_height / vae_stride, tile->dec_width / vae_stride);
}
} // namespace seedvr2_patch_input
