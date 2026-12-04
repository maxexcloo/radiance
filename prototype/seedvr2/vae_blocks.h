// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "vae_stem.h"

namespace seedvr2_vae {
using namespace rad::arch;

constexpr int groups = 32, widths[] = {128, 256, 512, 512};
struct Layer {
    rad_buf activated, output;
    rad_weight gamma, beta, weight, bias;
    rad_op norm, silu, conv;
};
struct Residual {
    Layer layers[2];
    rad_weight weight, bias;
    rad_buf projected;
    rad_op project;
};
struct Level {
    Residual blocks[2];
    rad_buf grid, output;
    int32_t shape[3];
    rad_weight down_weight, down_bias;
    rad_op down;
};
struct EncoderBlocks {
    Level levels[4];
    rad_buf stats;
};
static EncoderBlocks encoders[RAD_MAX_SLOTS];

static rad_weight weight(RadBuilder* b, const char* key, std::initializer_list<int64_t> shape,
                         uint32_t dtype = RAD_BF16) {
    if (map_copy(b, key, key) < 0) return {};
    return decl_w(b, key, dtype, shape, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, grp_model());
}

static int declare_layer(RadBuilder* b, Layer& l, Names& names, const char* norm, const char* conv,
                         const char* act, const char* out, int cin, int cout, int64_t cap,
                         rad_buf stats, rad_buf grid, rad_buf input, rad_buf skip = 0) {
    l.gamma = weight(b, names.f("%s.weight", norm), {cin});
    l.beta = weight(b, names.f("%s.bias", norm), {cin});
    l.weight = weight(b, names.f("%s.weight", conv), {cout, cin, 3, 3, 3});
    l.bias = weight(b, names.f("%s.bias", conv), {cout});
    l.activated = decl_b(b, act, RAD_BF16, {cap, cin});
    l.output = decl_b(b, out, RAD_BF16, {cap, cout});
    if (!l.gamma || !l.beta || !l.weight || !l.bias || !l.activated || !l.output) return RAD_E_INVAL;
    l.norm = rw(b, RAD_OP(b, "group_norm", RAD_PARAMS(RAD_RANGE("M", 1, cap), RAD_INT("n", cin),
                RAD_INT("groups", groups), RAD_F64("eps", 1e-6), RAD_STR("act", "none"),
                RAD_STR("dtype", "bf16")), RAD_WEIGHTS(l.gamma, l.beta)),
                {input, stats}, {l.activated, stats});
    // The graph rounds the affine GroupNorm result before SiLU.
    l.silu = unary(b, "silu", cap, cin, l.activated, l.activated);
    l.conv = RAD_OP(b, "conv3d_ndhwc", RAD_PARAMS(RAD_RANGE("M", 1, cap), RAD_INT("cin", cin),
                RAD_INT("cout", cout), RAD_INT("k", 3), RAD_INT("kt", 3), RAD_STR("tpad", "causal"),
                RAD_STR("dtype", "bf16")), RAD_WEIGHTS(l.weight, l.bias));
    if (skip) rw(b, l.conv, {l.activated, grid, skip}, {l.output});
    else rw(b, l.conv, {l.activated, grid}, {l.output});
    return l.norm && l.silu && l.conv ? RAD_OK : RAD_E_NOKERNEL;
}

static int declare_residual(RadBuilder* b, Residual& r, const char* scope, int cin, int cout,
                            int64_t cap, rad_buf stats, rad_buf grid, rad_buf& input) {
    Names names;
    auto skip = input;
    r.projected = 0;
    if (cin != cout) {
        r.weight = weight(b, names.f("%s.conv_shortcut.weight", scope), {cout, cin});
        r.bias = weight(b, names.f("%s.conv_shortcut.bias", scope), {cout});
        r.projected = decl_b(b, names.f("%s.skip", scope), RAD_BF16, {cap, cout});
        if (!r.weight || !r.bias || !r.projected) return RAD_E_INVAL;
        r.project = gemm_bias_op(b, cap, cout, cin, r.weight, r.bias, input, r.projected);
        if (!r.project) return RAD_E_NOKERNEL;
        skip = r.projected;
    }
    for (int j = 0; j < 2; ++j) {
        auto& l = r.layers[j];
        RAD_ARCH_TRY(declare_layer(b, l, names, names.f("%s.norm%d", scope, j + 1),
            names.f("%s.conv%d", scope, j + 1), names.f("%s.act%d", scope, j + 1),
            names.f("%s.out%d", scope, j + 1), j ? cout : cin, cout, cap, stats, grid, input, j ? skip : 0));
        input = l.output;
    }
    return RAD_OK;
}

static int declare_blocks(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx, int count) {
    RAD_ARCH_TRY(seedvr2_vae_stem::declare(b, meta, ctx));
    const int slot = rad_build_slot(ctx);
    const auto& stem = seedvr2_vae_stem::stems[slot];
    auto& e = encoders[slot];
    int64_t cap = stem.capacity;
    if (cap > 0xffff0000LL / (widths[0] * 2)) return RAD_E_SHAPE;
    e.stats = decl_b(b, "vae.group_stats", RAD_F32, {1, groups * (2 + 3 * 1024)});
    if (!e.stats) return RAD_E_INVAL;
    Names names;
    rad_buf input = stem.output;
    for (int i = 0; i < count; ++i) {
        auto& level = e.levels[i];
        const int ch = widths[i];
        const auto scope = names.f("vae.encoder.down_blocks.%d", i);
        level.grid = i ? decl_b(b, names.f("%s.grid", scope), RAD_I32, {3}, RAD_BUF_PERSIST) : stem.grid;
        if (!level.grid) return RAD_E_INVAL;
        for (int j = 0; j < 2; ++j) {
            const int cin = i && !j ? widths[i - 1] : ch;
            RAD_ARCH_TRY(declare_residual(b, level.blocks[j], names.f("%s.resnets.%d", scope, j),
                                          cin, ch, cap, e.stats, level.grid, input));
        }
        if (i == 3) {
            level.output = input;
            break;
        }
        cap /= 4;
        const auto dw = names.f("%s.downsamplers.0.conv.weight", scope);
        level.down_weight = i ? weight(b, dw, {ch, ch, 3, 3, 3}) : weight(b, dw, {ch, ch, 3, 3});
        level.down_bias = weight(b, names.f("%s.downsamplers.0.conv.bias", scope), {ch});
        level.output = decl_b(b, names.f("%s.downsampled", scope), RAD_BF16, {cap, ch});
        if (!level.output || !level.down_weight || !level.down_bias) return RAD_E_INVAL;
        if (!i) {
            level.down = rw(b, RAD_OP(b, "conv2d_nhwc", RAD_PARAMS(RAD_RANGE("M", 1, cap),
                RAD_INT("cin", ch), RAD_INT("cout", ch), RAD_INT("k", 3), RAD_INT("stride", 2),
                RAD_STR("pad", "down"), RAD_INT("up", 1), RAD_STR("dtype", "bf16")),
                RAD_WEIGHTS(level.down_weight, level.down_bias)), {input}, {level.output});
        } else {
            level.down = rw(b, RAD_OP(b, "conv3d_ndhwc", RAD_PARAMS(RAD_RANGE("M", 1, cap),
                RAD_INT("cin", ch), RAD_INT("cout", ch), RAD_INT("k", 3), RAD_INT("kt", 3),
                RAD_INT("stride", 2), RAD_INT("stride_t", 2), RAD_STR("tpad", "causal"),
                RAD_STR("pad", "down"), RAD_STR("dtype", "bf16")),
                RAD_WEIGHTS(level.down_weight, level.down_bias)), {input, level.grid}, {level.output});
        }
        if (!level.down) return RAD_E_NOKERNEL;
        input = level.output;
    }
    return RAD_OK;
}

static int issue_layer(RadCtx* c, const Layer& l, rad_buf stats, rad_buf grid, int64_t rows,
                       rad_buf input, rad_buf skip = 0) {
    const auto act = brows(l.activated, rows);
    RAD_ARCH_TRY(RAD_ISSUE_N(c, l.norm, rows, brows(input, rows), RAD_W(l.gamma), RAD_W(l.beta),
                             RAD_NONE, RAD_B(stats), act));
    RAD_ARCH_TRY(RAD_ISSUE_N(c, l.silu, rows, act, act));
    return RAD_ISSUE_N(c, l.conv, rows, act, RAD_W(l.weight), RAD_W(l.bias),
                       RAD_B(grid), skip ? brows(skip, rows) : RAD_NONE, brows(l.output, rows));
}

static int issue_residual(RadCtx* c, const Residual& r, rad_buf stats, rad_buf grid, int64_t rows,
                          rad_buf& input) {
    rad_buf skip = input;
    if (r.projected) {
        skip = r.projected;
        RAD_ARCH_TRY(RAD_ISSUE_N(c, r.project, rows, brows(input, rows), RAD_W(r.weight),
                                 RAD_W(r.bias), RAD_NONE, brows(skip, rows)));
    }
    RAD_ARCH_TRY(issue_layer(c, r.layers[0], stats, grid, rows, input));
    RAD_ARCH_TRY(issue_layer(c, r.layers[1], stats, grid, rows, r.layers[0].output, skip));
    input = r.layers[1].output;
    return RAD_OK;
}

static int issue_blocks(RadCtx* c, const RadBatch* batch, int count) {
    RAD_ARCH_TRY(seedvr2_vae_stem::encode(c, batch));
    const auto& stem = seedvr2_vae_stem::stems[rad_slot(c)];
    auto& e = encoders[rad_slot(c)];
    int h = stem.shape[1], w = stem.shape[2];
    rad_buf input = stem.output;
    for (int i = 0; i < count; ++i) {
        auto& level = e.levels[i];
        const int64_t rows = int64_t(h) * w;
        if (i) {
            level.shape[0] = 1;
            level.shape[1] = h;
            level.shape[2] = w;
            if (rad_memcpy_async(rad_buf_ptr(c, level.grid), level.shape, sizeof(level.shape), rad_stream(c)) < 0)
                return rad_step_fail(c, "SeedVR2 encoder level grid upload failed");
        }
        for (const auto& block : level.blocks)
            RAD_ARCH_TRY(issue_residual(c, block, e.stats, level.grid, rows, input));
        if (i == 3) break;
        if (!i) {
            RAD_ARCH_TRY(RAD_ISSUE_N(c, level.down, rows / 4,
                RAD_P_T2(rad_buf_ptr(c, input), RAD_BF16, h, w * widths[i]),
                RAD_W(level.down_weight), RAD_W(level.down_bias),
                RAD_P_T2(rad_buf_ptr(c, level.output), RAD_BF16, h / 2, (w / 2) * widths[i])));
        } else {
            RAD_ARCH_TRY(RAD_ISSUE_N(c, level.down, rows / 4, brows(input, rows),
                RAD_W(level.down_weight), RAD_W(level.down_bias), RAD_B(level.grid), RAD_NONE,
                brows(level.output, rows / 4)));
        }
        input = level.output;
        h /= 2;
        w /= 2;
    }
    return RAD_OK;
}
} // namespace seedvr2_vae
