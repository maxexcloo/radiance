// SPDX-License-Identifier: Apache-2.0
#include <arch/rad_arch.h>

namespace seedvr2_patch_input {
using namespace rad::arch;

constexpr int channels = 33, patch = 4 * channels, hidden = 2560;

struct Projection {
    int64_t capacity;
    rad_buf latent, grid, packed, output;
    rad_weight weight, bias;
    rad_op pack, project;
};
static Projection models[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta*, const RadBuildCtx* ctx) {
    const int slot = rad_build_slot(ctx);
    if (ctx->world_size != 1 || ctx->rank || slot < 0 || slot >= RAD_MAX_SLOTS)
        return RAD_E_INVAL;
    const int64_t rows = ctx->max_tok;
    if (rows < 1 || rows > INT32_MAX / 4) return RAD_E_SHAPE;
    Projection& m = models[slot];
    m.capacity = rows;
    // Boundary inputs from conditioning: BF16 voxel rows and device I32 {1, height, width}.
    m.latent = decl_b(b, "dit.input_latent", RAD_BF16, {4 * rows, channels}, RAD_BUF_PERSIST);
    m.grid = decl_b(b, "dit.latent_grid", RAD_I32, {3}, RAD_BUF_PERSIST);
    m.packed = decl_b(b, "dit.input_patches", RAD_BF16, {rows, patch});
    m.output = decl_b(b, "dit.hidden", RAD_BF16, {rows, hidden});
    if (!m.latent || !m.grid || !m.packed || !m.output) return RAD_E_INVAL;

    constexpr auto weight = "dit.input_projection.weight", bias = "dit.input_projection.bias";
    RAD_ARCH_TRY(map_copy(b, weight, weight));
    RAD_ARCH_TRY(map_copy(b, bias, bias));
    m.weight = decl_w(b, weight, RAD_BF16, {hidden, patch}, RAD_ACCESS_PER_REQUEST,
                      RAD_SHARD_NONE, grp_model());
    m.bias = decl_w(b, bias, RAD_BF16, {hidden}, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, grp_model());
    if (!m.weight || !m.bias) return RAD_E_INVAL;

    m.pack = rw(b, RAD_OP(b, "s2d3d", RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("C", channels),
                          RAD_INT("st", 1), RAD_INT("sh", 2), RAD_INT("sw", 2),
                          RAD_STR("mode", "copy"), RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS),
                {m.latent, m.grid}, {m.packed});
    m.project = rw(b, RAD_OP(b, "gemm_nt_bias", RAD_PARAMS(RAD_RANGE("M", 1, rows),
                             RAD_INT("N", hidden), RAD_INT("K", patch), RAD_STR("dtype", "bf16")),
                             RAD_WEIGHTS(m.weight, m.bias)), {m.packed}, {m.output});
    return m.pack && m.project ? RAD_OK : RAD_E_NOKERNEL;
}

static void step(RadCtx* c, const RadBatch* batch) {
    const auto& m = models[rad_slot(c)];
    const int64_t rows = batch->n_tok;
    if (batch->gen != RAD_GEN_PASS_DENOISE || rows < 1 || rows > m.capacity) {
        rad_step_fail(c, "SeedVR2 input projection requires a denoise pass within its patch capacity");
        return;
    }
    if (RAD_ISSUE_N(c, m.pack, rows, brows(m.latent, 4 * rows), RAD_B(m.grid),
                    brows(m.packed, rows)) < 0) return;
    RAD_ISSUE_N(c, m.project, rows, brows(m.packed, rows), RAD_W(m.weight), RAD_W(m.bias),
                RAD_NONE, brows(m.output, rows));
}
} // namespace seedvr2_patch_input

RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2_patch_input, "seedvr2_3b_patch_input", "", "0.1", "SeedVR2 3B input projection")
