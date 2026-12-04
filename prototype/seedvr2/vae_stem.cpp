// SPDX-License-Identifier: Apache-2.0
#include <arch/rad_arch.h>

namespace seedvr2_vae_stem {
using namespace rad::arch;

constexpr int rgb = 3, padded = 8, features = 128;

struct Stem {
    int64_t capacity;
    int32_t shape[3];
    rad_buf input, grid, output;
    rad_weight weight, bias;
    rad_op copy, zero, conv;
};
static Stem stems[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta*, const RadBuildCtx* ctx) {
    const int slot = rad_build_slot(ctx);
    if (ctx->rank || ctx->world_size != 1 || slot < 0 || slot >= RAD_MAX_SLOTS)
        return RAD_E_INVAL;
    Stem& s = stems[slot];
    // One NaDiT patch covers 16x16 pixels. Device convolution uses 32-bit input byte offsets.
    if (ctx->max_tok < 1 || ctx->max_tok > 0xffff0000LL / (256 * padded * 2))
        return RAD_E_SHAPE;
    s.capacity = ctx->max_tok * 256;
    s.grid = decl_b(b, "vae.pixel_grid", RAD_I32, {3}, RAD_BUF_PERSIST);
    s.input = decl_b(b, "vae.padded_rgb", RAD_BF16, {s.capacity, padded});
    s.output = decl_b(b, "vae.encoder.stem", RAD_BF16, {s.capacity, features});
    constexpr auto w = "vae.encoder.conv_in.weight", bias = "vae.encoder.conv_in.bias";
    RAD_ARCH_TRY(map_copy(b, w, w));
    RAD_ARCH_TRY(map_copy(b, bias, bias));
    s.weight = decl_w(b, w, RAD_BF16, {features, padded, 3, 3, 3}, RAD_ACCESS_PER_REQUEST,
                      RAD_SHARD_NONE, grp_model());
    s.bias = decl_w(b, bias, RAD_BF16, {features}, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, grp_model());
    if (!s.input || !s.grid || !s.output || !s.weight || !s.bias) return RAD_E_INVAL;
    s.copy = rw(b, RAD_OP(b, "cast", RAD_PARAMS(RAD_RANGE("M", 1, s.capacity), RAD_INT("n", rgb),
                          RAD_STR("from", "bf16"), RAD_STR("to", "bf16")), RAD_NOWEIGHTS), {}, {s.input});
    s.zero = rw(b, RAD_OP(b, "fill", RAD_PARAMS(RAD_RANGE("M", 1, s.capacity),
                          RAD_INT("n", padded - rgb), RAD_STR("dtype", "bf16"), RAD_F64("value", 0)),
                          RAD_NOWEIGHTS), {}, {s.input});
    // The first frame supplies both missing history planes. Spatial padding is zero.
    s.conv = rw(b, RAD_OP(b, "conv3d_ndhwc", RAD_PARAMS(RAD_RANGE("M", 1, s.capacity),
                          RAD_INT("cin", padded), RAD_INT("cout", features), RAD_INT("k", 3),
                          RAD_INT("kt", 3), RAD_STR("tpad", "causal"), RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(s.weight, s.bias)), {s.input, s.grid}, {s.output});
    return s.copy && s.zero && s.conv ? RAD_OK : RAD_E_NOKERNEL;
}

static void step(RadCtx* c, const RadBatch* batch) {
    auto& s = stems[rad_slot(c)];
    const auto* tile = batch->gen_b;
    if (batch->gen != RAD_GEN_PASS_COND || !tile || tile->n_px != 1 || !tile->px || !tile->px_h ||
        tile->px_h[0] != 0 || tile->px_h[1] <= 0 || tile->px_h[2] <= 0) {
        rad_step_fail(c, "SeedVR2 VAE stem requires one RGB tile");
        return;
    }
    const int h = tile->px_h[1], w = tile->px_h[2];
    const int64_t rows = int64_t(h) * w;
    if (rows > s.capacity || h % 16 || w % 16) {
        rad_step_fail(c, "SeedVR2 VAE stem requires a 16-aligned tile within capacity");
        return;
    }
    s.shape[0] = 1;
    s.shape[1] = h;
    s.shape[2] = w;
    if (rad_memcpy_async(rad_buf_ptr(c, s.grid), s.shape, sizeof(s.shape), rad_stream(c)) < 0) {
        rad_step_fail(c, "SeedVR2 VAE pixel grid upload failed");
        return;
    }
    // The restoration driver already hands COND interleaved BF16 RGB in [-1, 1].
    if (RAD_ISSUE_N(c, s.copy, rows, RAD_P_T2(tile->px, RAD_BF16, rows, rgb),
                    bcol(s.input, 0, rgb, rows)) < 0) return;
    if (RAD_ISSUE_N(c, s.zero, rows, bcol(s.input, rgb, padded - rgb, rows)) < 0) return;
    RAD_ISSUE_N(c, s.conv, rows, brows(s.input, rows), RAD_W(s.weight), RAD_W(s.bias),
                RAD_B(s.grid), RAD_NONE, brows(s.output, rows));
}
} // namespace seedvr2_vae_stem

RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2_vae_stem, "seedvr2_vae_stem", "", "0.1", "SeedVR2 causal VAE input convolution")
