// SPDX-License-Identifier: Apache-2.0
#include "vae_attention.h"
#include "vae_upsample.h"

namespace seedvr2_vae_decoder_input {
using namespace seedvr2_vae;

constexpr int latent_channels = 16, features = 512;
constexpr int widths[] = {512, 512, 256, 128};
struct UpBlock {
    Residual blocks[3];
    Upsample up;
};
struct Decoder {
    int64_t capacity;
    rad_buf latent, scaled, grid, stem, stats;
    UpBlock levels[std::size(widths)];
    Layer output;
    Residual first, second;
    FrameAttention attention;
    int32_t shape[3];
    rad_weight inverse, kernel, bias;
    rad_op scale, conv;
};
static Decoder decoders[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta*, const RadBuildCtx* ctx) {
    const int slot = rad_build_slot(ctx);
    if (ctx->rank || ctx->world_size != 1 || slot < 0 || slot >= RAD_MAX_SLOTS) return RAD_E_INVAL;
    if (ctx->max_tok < 1 || ctx->max_tok > 0xffff0000LL / (4 * features * 2)) return RAD_E_SHAPE;
    auto& d = decoders[slot];
    d.capacity = ctx->max_tok * 4;
    d.latent = decl_b(b, "dit.denoised_latent", RAD_BF16, {d.capacity, latent_channels}, RAD_BUF_PERSIST);
    d.scaled = decl_b(b, "vae.decoder.unscaled_latent", RAD_BF16, {d.capacity, latent_channels});
    d.grid = decl_b(b, "vae.decoder.grid", RAD_I32, {3}, RAD_BUF_PERSIST);
    d.stem = decl_b(b, "vae.decoder.stem", RAD_BF16, {d.capacity, features});
    d.inverse = weight(b, "vae.inverse_scaling_factor", {1}, RAD_F32);
    d.kernel = weight(b, "vae.decoder.conv_in.weight", {features, latent_channels, 3, 3, 3});
    d.bias = weight(b, "vae.decoder.conv_in.bias", {features});
    if (!d.latent || !d.scaled || !d.grid || !d.stem || !d.inverse || !d.kernel || !d.bias) return RAD_E_INVAL;
    d.scale = rw(b, RAD_OP(b, "scale", RAD_PARAMS(RAD_RANGE("M", 1, d.capacity),
                 RAD_INT("n", latent_channels), RAD_STR("dtype", "bf16")), RAD_WEIGHTS(d.inverse)),
                 {d.latent}, {d.scaled});
    d.conv = rw(b, RAD_OP(b, "conv3d_ndhwc", RAD_PARAMS(RAD_RANGE("M", 1, d.capacity),
                RAD_INT("cin", latent_channels), RAD_INT("cout", features), RAD_INT("k", 3),
                RAD_INT("kt", 3), RAD_STR("tpad", "causal"), RAD_STR("dtype", "bf16")),
                RAD_WEIGHTS(d.kernel, d.bias)), {d.scaled, d.grid}, {d.stem});
    if (!d.scale || !d.conv) return RAD_E_NOKERNEL;
    d.stats = decl_b(b, "vae.decoder.group_stats", RAD_F32, {1, groups * (2 + 3 * 1024)});
    if (!d.stats) return RAD_E_INVAL;
    rad_buf input = d.stem;
    RAD_ARCH_TRY(declare_residual(b, d.first, "vae.decoder.mid_block.resnets.0",
                            features, features, d.capacity, d.stats, d.grid, input));
    RAD_ARCH_TRY(declare_attention(b, d.attention, "vae.decoder.mid_block", features, d.capacity, input));
    RAD_ARCH_TRY(declare_residual(b, d.second, "vae.decoder.mid_block.resnets.1",
                            features, features, d.capacity, d.stats, d.grid, input));
    Names names;
    int64_t cap = d.capacity;
    rad_buf grid = d.grid;
    int cin = features;
    for (size_t i = 0; i < std::size(widths); ++i) {
        const int ch = widths[i];
        auto& level = d.levels[i];
        const auto scope = names.f("vae.decoder.up_blocks.%zu", i);
        const bool upsample = i + 1 < std::size(widths);
        if (cap > 0xffff0000LL / (2 * (upsample ? ch * 4 : cin))) return RAD_E_SHAPE;
        for (int j = 0; j < 3; ++j) {
            RAD_ARCH_TRY(declare_residual(b, level.blocks[j], names.f("%s.resnets.%d", scope, j),
                                         cin, ch, cap, d.stats, grid, input));
            cin = ch;
        }
        if (!upsample) break;
        RAD_ARCH_TRY(declare_upsample(b, level.up, names.f("%s.upsamplers.0", scope), ch, cap, grid, input));
        cap *= 4;
        grid = level.up.grid;
    }
    return declare_layer(b, d.output, names, "vae.decoder.conv_norm_out", "vae.decoder.conv_out",
                         "vae.decoder.final_act", "vae.decoder.rgb", cin, 3, cap, d.stats, grid, input);
}

static void step(RadCtx* c, const RadBatch* batch) {
    auto& d = decoders[rad_slot(c)];
    const auto* tile = batch->gen_b;
    if (batch->gen != RAD_GEN_PASS_DECODE || !tile || tile->dec_height <= 0 || tile->dec_width <= 0 ||
        tile->dec_height % 16 || tile->dec_width % 16) {
        rad_step_fail(c, "SeedVR2 decoder requires a 16-aligned still decode tile");
        return;
    }
    const int h = tile->dec_height / 8, w = tile->dec_width / 8;
    const int64_t rows = int64_t(h) * w;
    if (rows > d.capacity || batch->n_tok != rows / 4) {
        rad_step_fail(c, "SeedVR2 decoder tile exceeds capacity or mismatches the patch count");
        return;
    }
    d.shape[0] = 1;
    d.shape[1] = h;
    d.shape[2] = w;
    if (rad_memcpy_async(rad_buf_ptr(c, d.grid), d.shape, sizeof(d.shape), rad_stream(c)) < 0) {
        rad_step_fail(c, "SeedVR2 decoder grid upload failed");
        return;
    }
    if (RAD_ISSUE_N(c, d.scale, rows, brows(d.latent, rows), RAD_W(d.inverse), brows(d.scaled, rows)) < 0) return;
    if (RAD_ISSUE_N(c, d.conv, rows, brows(d.scaled, rows), RAD_W(d.kernel), RAD_W(d.bias),
                    RAD_B(d.grid), RAD_NONE, brows(d.stem, rows)) < 0) return;
    rad_buf input = d.stem;
    if (issue_residual(c, d.first, d.stats, d.grid, rows, input) < 0) return;
    if (issue_attention(c, d.attention, h, w, input) < 0) return;
    if (issue_residual(c, d.second, d.stats, d.grid, rows, input) < 0) return;
    int height = h, width = w;
    rad_buf grid = d.grid;
    for (size_t i = 0; i < std::size(widths); ++i) {
        auto& level = d.levels[i];
        for (const auto& block : level.blocks)
            if (issue_residual(c, block, d.stats, grid, int64_t(height) * width, input) < 0) return;
        if (i + 1 == std::size(widths)) break;
        if (issue_upsample(c, level.up, grid, height, width, input) < 0) return;
        grid = level.up.grid;
        height *= 2;
        width *= 2;
    }
    issue_layer(c, d.output, d.stats, grid, int64_t(height) * width, input);
}
} // namespace seedvr2_vae_decoder_input
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2_vae_decoder_input, "seedvr2_vae_decoder_input", "", "0.1", "SeedVR2 s8 still decoder")
