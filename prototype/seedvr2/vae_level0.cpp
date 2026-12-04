// SPDX-License-Identifier: Apache-2.0
#include "vae_stem.h"

namespace seedvr2_vae_level0 {
using namespace rad::arch;
using seedvr2_vae_stem::features;

constexpr int blocks = 2, groups = 32;
struct Layer {
    rad_buf activated, output;
    rad_weight gamma, beta, weight, bias;
    rad_op norm, silu, conv;
};
struct Level {
    Layer layers[blocks][2];
    rad_buf stats, output;
    rad_weight down_weight, down_bias;
    rad_op down;
};
static Level levels[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    RAD_ARCH_TRY(seedvr2_vae_stem::declare(b, meta, ctx));
    const int slot = rad_build_slot(ctx);
    const auto& stem = seedvr2_vae_stem::stems[slot];
    auto& level = levels[slot];
    const int64_t cap = stem.capacity;
    if (cap > 0xffff0000LL / (features * 2)) return RAD_E_SHAPE;
    level.stats = decl_b(b, "vae.group_stats", RAD_F32, {1, groups * (2 + 3 * 1024)});
    if (!level.stats) return RAD_E_INVAL;
    Names names("vae.encoder.down_blocks.0");
    auto weight = [&](const char* key, std::initializer_list<int64_t> shape) {
        if (map_copy(b, key, key) < 0) return rad_weight{};
        return decl_w(b, key, RAD_BF16, shape, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, grp_model());
    };
    rad_buf input = stem.output;
    for (int block = 0; block < blocks; ++block) {
        const rad_buf skip = input;
        for (int j = 0; j < 2; ++j) {
            auto& l = level.layers[block][j];
            auto key = [&](const char* kind, const char* field) {
                return names.f("resnets.%d.%s%d.%s", block, kind, j + 1, field);
            };
            l.gamma = weight(key("norm", "weight"), {features});
            l.beta = weight(key("norm", "bias"), {features});
            l.weight = weight(key("conv", "weight"), {features, features, 3, 3, 3});
            l.bias = weight(key("conv", "bias"), {features});
            l.activated = decl_b(b, names.f("resnets.%d.act%d", block, j + 1), RAD_BF16, {cap, features});
            l.output = decl_b(b, names.f("resnets.%d.out%d", block, j + 1), RAD_BF16, {cap, features});
            if (!l.gamma || !l.beta || !l.weight || !l.bias || !l.activated || !l.output) return RAD_E_INVAL;
            l.norm = rw(b, RAD_OP(b, "group_norm", RAD_PARAMS(RAD_RANGE("M", 1, cap), RAD_INT("n", features),
                        RAD_INT("groups", groups), RAD_F64("eps", 1e-6), RAD_STR("act", "none"),
                        RAD_STR("dtype", "bf16")), RAD_WEIGHTS(l.gamma, l.beta)),
                        {input, level.stats}, {l.activated, level.stats});
            // The checkpoint graph rounds the affine GroupNorm result before SiLU.
            l.silu = unary(b, "silu", cap, features, l.activated, l.activated);
            l.conv = RAD_OP(b, "conv3d_ndhwc", RAD_PARAMS(RAD_RANGE("M", 1, cap), RAD_INT("cin", features),
                        RAD_INT("cout", features), RAD_INT("k", 3), RAD_INT("kt", 3), RAD_STR("tpad", "causal"),
                        RAD_STR("dtype", "bf16")), RAD_WEIGHTS(l.weight, l.bias));
            if (!l.norm || !l.silu || !l.conv) return RAD_E_NOKERNEL;
            if (j) rw(b, l.conv, {l.activated, stem.grid, skip}, {l.output});
            else rw(b, l.conv, {l.activated, stem.grid}, {l.output});
            input = l.output;
        }
    }
    level.down_weight = weight(names.f("downsamplers.0.conv.weight"), {features, features, 3, 3});
    level.down_bias = weight(names.f("downsamplers.0.conv.bias"), {features});
    level.output = decl_b(b, names.f("downsampled"), RAD_BF16, {cap / 4, features});
    if (!level.output || !level.down_weight || !level.down_bias) return RAD_E_INVAL;
    level.down = rw(b, RAD_OP(b, "conv2d_nhwc", RAD_PARAMS(RAD_RANGE("M", 1, cap / 4),
                    RAD_INT("cin", features), RAD_INT("cout", features), RAD_INT("k", 3),
                    RAD_INT("stride", 2), RAD_STR("pad", "down"), RAD_INT("up", 1), RAD_STR("dtype", "bf16")),
                    RAD_WEIGHTS(level.down_weight, level.down_bias)), {input}, {level.output});
    return level.down ? RAD_OK : RAD_E_NOKERNEL;
}

static void step(RadCtx* c, const RadBatch* batch) {
    if (seedvr2_vae_stem::encode(c, batch) < 0) return;
    const auto& stem = seedvr2_vae_stem::stems[rad_slot(c)];
    const auto& level = levels[rad_slot(c)];
    const int64_t rows = int64_t(stem.shape[1]) * stem.shape[2];
    auto input = brows(stem.output, rows);
    for (const auto& block : level.layers) {
        const auto skip = input;
        for (int j = 0; j < 2; ++j) {
            const auto& l = block[j];
            const auto activated = brows(l.activated, rows);
            if (RAD_ISSUE_N(c, l.norm, rows, input, RAD_W(l.gamma), RAD_W(l.beta), RAD_NONE,
                            RAD_B(level.stats), activated) < 0) return;
            if (RAD_ISSUE_N(c, l.silu, rows, activated, activated) < 0) return;
            input = brows(l.output, rows);
            if (RAD_ISSUE_N(c, l.conv, rows, activated, RAD_W(l.weight), RAD_W(l.bias),
                            RAD_B(stem.grid), j ? skip : RAD_NONE, input) < 0) return;
        }
    }
    const int h = stem.shape[1], w = stem.shape[2];
    const rad_buf last = level.layers[blocks - 1][1].output;
    RAD_ISSUE_N(c, level.down, rows / 4,
                RAD_P_T2(rad_buf_ptr(c, last), RAD_BF16, h, w * features),
                RAD_W(level.down_weight), RAD_W(level.down_bias),
                RAD_P_T2(rad_buf_ptr(c, level.output), RAD_BF16, h / 2, (w / 2) * features));
}
} // namespace seedvr2_vae_level0
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2_vae_level0, "seedvr2_vae_level0", "", "0.1", "SeedVR2 causal VAE encoder level zero")
