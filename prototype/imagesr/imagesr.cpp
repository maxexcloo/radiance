// SPDX-License-Identifier: Apache-2.0
#include <arch/rad_vae2d.h>

#include <algorithm>
#include <array>
#include <limits>

namespace imagesr {
using namespace rad::arch;

constexpr int64_t channels[] = {128, 256, 512, 512};
#ifndef IMAGESR_FIT_TILE
#define IMAGESR_FIT_TILE 1024
#endif
constexpr int64_t tile = IMAGESR_FIT_TILE, latent_side = tile / 8, patch_side = latent_side / 2;
constexpr int64_t z = 16, tokens = patch_side * patch_side, dim = 2560, ff = 10240;
constexpr int64_t head_dim = 128, heads = dim / head_dim;
constexpr float scaling_factor = 0.3611f;
constexpr std::array factors{1, 2, 4};

struct Scale {
    int row;
    double timestep;
};

struct BlockModulation {
    rad_weight modulation{}, cross_bias{};
    rad_op attn_mod{}, ff_mod{}, attn_res{}, ff_res{};
};

struct OutputModulation {
    rad_weight weight{};
    rad_op norm{}, correction{};
};

struct Linear {
    rad_op op{};
    rad_weight w{}, bias{};
    rad_buf out{};
};

struct Block {
    Linear query, key, value, attention_out, ff_in, ff_out;
    std::array<BlockModulation, factors.size()> scales;
    rad_weight qnorm{}, knorm{};
    rad_op rotary{}, attention{}, gelu{};
    rad_buf attn_input{}, ff_input{}, attn_value{}, activation{};
};

struct Activation {
    size_t after;
    VImg image;
    rad_op silu;
};

struct AutoencoderPath : Vae {
    std::vector<Activation> activations;

    VImg activate(const VImg& x, const char* checkpoint) {
        VImg y = gnorm(x, false, checkpoint, 32, 1e-6);
        const rad_op op = rw(b, RAD_OP(b, "silu",
            RAD_PARAMS(RAD_RANGE("M", 1, px_at(y.lvl)), RAD_INT("n", y.ch), RAD_STR("dtype", "bf16")),
            RAD_NOWEIGHTS), {y.buf}, {y.buf});
        activations.push_back({ops.size(), y, op});
        return y;
    }

    VImg residual(const VImg& x, int64_t width, const char* checkpoint) {
        VImg skip = x;
        if (x.ch != width)
            skip = conv(x, width, 1, 1, 1, "same", nm->f("%s.conv_shortcut", checkpoint));
        VImg y = activate(x, nm->f("%s.norm1", checkpoint));
        y = conv(y, width, 3, 1, 1, "same", nm->f("%s.conv1", checkpoint));
        y = activate(y, nm->f("%s.norm2", checkpoint));
        y = conv(y, width, 3, 1, 1, "same", nm->f("%s.conv2", checkpoint));
        return add(y, skip);
    }

    void run(RadCtx* c, int64_t h, int64_t w, const RadOperand& cu, const void* input) const {
        size_t begin = 0;
        for (const Activation& a : activations) {
            issue(c, h, w, cu, input, begin, a.after);
            const int64_t rows = side(h, a.image.lvl, down) * side(w, a.image.lvl, down);
            const auto y = brows(a.image.buf, rows);
            RAD_ISSUE_N(c, a.silu, rows, y, y);
            begin = a.after;
        }
        issue(c, h, w, cu, input, begin);
    }
};

struct Model {
    Names names{""};
    AutoencoderPath encoder, decoder;
    VImg moments, pixels;
    rad_buf enc_cu{}, dec_cu{}, latent{}, patches{}, updated{}, rgb{};
    rad_op enc_bounds{}, dec_bounds{}, mode{}, pack{}, quantise{};
    Linear embed, output;
    std::array<OutputModulation, factors.size()> scales;
    rad_buf output_input{};
    std::vector<Block> blocks;
};

static Model models[RAD_MAX_SLOTS];

static rad_weight weight(RadBuilder* b, const char* name, int dtype,
                         std::initializer_list<int64_t> shape, int layer) {
    if (map_copy(b, name, name) < 0) return RAD_NULL_HANDLE;
    return decl_w(b, name, dtype, shape, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, grp_layer(layer));
}

static rad_weight table_row(RadBuilder* b, Names& names, const char* from,
                            int dtype, int64_t width, int layer, int factor, int row) {
    const char* name = names.f("%s.x%d", from, factor);
    if (map_rows(b, name, {{from, row, 1}}) < 0) return RAD_NULL_HANDLE;
    return decl_w(b, name, dtype, {1, width}, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, grp_layer(layer));
}

static rad_op bounds(RadBuilder* b, rad_buf out) {
    return rw(b, RAD_OP(b, "cu_repeat", RAD_PARAMS(RAD_RANGE("M", 1, 2), RAD_INT("mult", 4)),
                        RAD_NOWEIGHTS), {}, {out});
}

static void declare_vae(RadBuilder* b, Model& m) {
    Names& n = m.names;
    AutoencoderPath& enc = m.encoder;
    enc.nm = &n;
    enc.b = b;
    enc.scope = "imagesr.enc";
    enc.down = true;
    enc.base_px = tile * tile;
    enc.first_group = 0;
    m.enc_cu = decl_b(b, "imagesr.enc.cu", RAD_I32, {2});
    m.enc_bounds = bounds(b, m.enc_cu);

    VImg x = enc.conv({0, 3, 0}, channels[0], 3, 1, 1, "same", "vae.encoder.conv_in");
    for (int i = 0; i < 4; ++i) {
        for (int r = 0; r < 2; ++r)
            x = enc.residual(x, channels[i], n.f("vae.encoder.down_blocks.%d.resnets.%d", i, r));
        if (i < 3)
            x = enc.conv(x, x.ch, 3, 2, 1, "down", n.f("vae.encoder.down_blocks.%d.downsamplers.0.conv", i));
    }
    x = enc.residual(x, x.ch, "vae.encoder.mid_block.resnets.0");
    x = enc.attention_gn(x, "vae.encoder.mid_block.attentions.0", 32, 1e-6);
    x = enc.residual(x, x.ch, "vae.encoder.mid_block.resnets.1");
    x = enc.activate(x, "vae.encoder.conv_norm_out");
    m.moments = enc.conv(x, 2 * z, 3, 1, 1, "same", "vae.encoder.conv_out");
    enc.attn_reads(m.enc_cu);

    m.latent = decl_b(b, "imagesr.mode", RAD_BF16, {latent_side * latent_side, z}, RAD_BUF_PERSIST);
    m.mode = rw(b, RAD_OP(b, "cast", RAD_PARAMS(RAD_RANGE("M", 1, latent_side * latent_side),
                 RAD_INT("n", z), RAD_STR("from", "bf16"), RAD_STR("to", "bf16")), RAD_NOWEIGHTS),
                 {m.moments.buf}, {m.latent});
}

static void declare_decoder(RadBuilder* b, Model& m) {
    Names& n = m.names;
    AutoencoderPath& dec = m.decoder;
    dec.nm = &n;
    dec.b = b;
    dec.scope = "imagesr.dec";
    dec.base_px = latent_side * latent_side;
    dec.first_group = 52;
    m.dec_cu = decl_b(b, "imagesr.dec.cu", RAD_I32, {2});
    m.dec_bounds = bounds(b, m.dec_cu);

    VImg x = dec.conv({m.blocks.empty() ? m.latent : m.updated, z, 0}, channels[3], 3, 1, 1, "same", "vae.decoder.conv_in");
    x = dec.residual(x, x.ch, "vae.decoder.mid_block.resnets.0");
    x = dec.attention_gn(x, "vae.decoder.mid_block.attentions.0", 32, 1e-6);
    x = dec.residual(x, x.ch, "vae.decoder.mid_block.resnets.1");
    for (int i = 0; i < 4; ++i) {
        for (int r = 0; r < 3; ++r)
            x = dec.residual(x, channels[3 - i], n.f("vae.decoder.up_blocks.%d.resnets.%d", i, r));
        if (i < 3)
            x = dec.conv(x, x.ch, 3, 1, 2, "same", n.f("vae.decoder.up_blocks.%d.upsamplers.0.conv", i));
    }
    x = dec.activate(x, "vae.decoder.conv_norm_out");
    m.pixels = dec.conv(x, 3, 3, 1, 1, "same", "vae.decoder.conv_out");
    dec.attn_reads(m.dec_cu);
#ifndef IMAGESR_RESTORATION_DRIVER
    m.rgb = decl_b(b, "imagesr.rgb", RAD_U8, {tile * tile, 3}, RAD_BUF_PERSIST);
    m.quantise = rw(b, RAD_OP(b, "to_rgba8", RAD_PARAMS(RAD_RANGE("M", 1, tile * tile),
                     RAD_INT("n", 3), RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {m.pixels.buf}, {m.rgb});
#endif
}

static Linear linear(RadBuilder* b, Names& n, const char* name, rad_buf input,
                     int64_t in, int64_t out, int layer, bool bias) {
    Linear l;
    l.out = decl_b(b, n.f("%s.result", name), RAD_BF16, {tokens, out});
    l.w = weight(b, n.f("%s.weight", name), RAD_BF16, {out, in}, layer);
    if (bias) {
        l.bias = weight(b, n.f("%s.bias", name), RAD_BF16, {out}, layer);
        l.op = rw(b, RAD_OP(b, "gemm_nt_bias",
                    RAD_PARAMS(RAD_RANGE("M", 1, tokens), RAD_INT("N", out), RAD_INT("K", in),
                               RAD_STR("dtype", "bf16")), RAD_WEIGHTS(l.w, l.bias)), {input}, {l.out});
    } else {
        l.op = rw(b, RAD_OP(b, "gemm_nt",
                    RAD_PARAMS(RAD_RANGE("M", 1, tokens), RAD_INT("N", out), RAD_INT("K", in),
                               RAD_STR("dtype", "bf16")), RAD_WEIGHTS(l.w)), {input}, {l.out});
    }
    return l;
}

static rad_op ada_norm(RadBuilder* b, rad_buf x, rad_buf out, rad_weight modulation,
                       int index, int parts) {
    return rw(b, RAD_OP(b, "imagesr_ada_norm",
                RAD_PARAMS(RAD_INT("M", tokens), RAD_INT("n", dim), RAD_INT("index", index),
                           RAD_INT("table_n", parts * dim)),
                RAD_WEIGHTS(modulation)), {x}, {out});
}

static rad_op residual(RadBuilder* b, rad_buf x, rad_buf update, rad_weight modulation,
                       rad_weight bias, int index) {
    const RadParam params[] = {
        RAD_INT("M", tokens), RAD_INT("n", dim), RAD_INT("index", index), RAD_INT("table_n", 6 * dim),
    };
    const rad_weight weights[] = {modulation, bias};
    return rw(b, rad_decl_op(b, "imagesr_residual", params, 4, weights, bias ? 2 : 1),
              {x, update}, {x});
}

static void declare_transformer(RadBuilder* b, Model& m, int layers,
                                const std::array<Scale, factors.size()>& scales) {
    Names& n = m.names;
    m.patches = decl_b(b, "imagesr.patches", RAD_BF16, {tokens, 4 * z});
    m.pack = rw(b, RAD_OP(b, "imagesr_pack",
                RAD_PARAMS(RAD_INT("M", tokens), RAD_INT("c", z), RAD_INT("side", patch_side),
                           RAD_F64("scale", scaling_factor)), RAD_NOWEIGHTS), {m.latent}, {m.patches});
    m.embed = linear(b, n, "transformer.visual_embeddings.in_layer", m.patches, 4 * z, dim, 1, true);
    const rad_buf x = m.embed.out;
    m.blocks.resize(layers);
    for (int i = 0; i < layers; ++i) {
        Block& l = m.blocks[i];
        const int group = i + 1;
        const auto prefix = n.f("transformer.visual_transformer_blocks.%d", i);
        l.attn_input = decl_b(b, n.f("%s.attn_input", prefix), RAD_BF16, {tokens, dim});
        for (size_t si = 0; si < scales.size(); ++si) {
            BlockModulation& mod = l.scales[si];
            mod.modulation = table_row(b, n, n.f("%s.visual_modulation_table", prefix),
                                       RAD_BF16, 6 * dim, group, factors[si], scales[si].row);
            mod.cross_bias = table_row(b, n, n.f("%s.xattn_bias_table", prefix),
                                       RAD_F32, dim, group, factors[si], scales[si].row);
            mod.attn_mod = ada_norm(b, x, l.attn_input, mod.modulation, 0, 6);
        }
        l.query = linear(b, n, n.f("%s.self_attention.to_query", prefix), l.attn_input, dim, dim, group, true);
        l.key = linear(b, n, n.f("%s.self_attention.to_key", prefix), l.attn_input, dim, dim, group, true);
        l.value = linear(b, n, n.f("%s.self_attention.to_value", prefix), l.attn_input, dim, dim, group, true);
        l.qnorm = weight(b, n.f("%s.self_attention.query_norm.weight", prefix), RAD_BF16, {head_dim}, group);
        l.knorm = weight(b, n.f("%s.self_attention.key_norm.weight", prefix), RAD_BF16, {head_dim}, group);
        l.rotary = rw(b, RAD_OP(b, "imagesr_qk",
                      RAD_PARAMS(RAD_INT("M", tokens), RAD_INT("head_dim", head_dim),
                                 RAD_INT("heads", heads), RAD_INT("side", patch_side)),
                      RAD_WEIGHTS(l.qnorm, l.knorm)), {l.query.out, l.key.out}, {l.query.out, l.key.out});
        l.attn_value = decl_b(b, n.f("%s.attn_value", prefix), RAD_BF16, {tokens, dim});
        l.attention = rw(b, RAD_OP(b, "attn_dense",
                         RAD_PARAMS(RAD_RANGE("M", 1, tokens), RAD_INT("head_dim", head_dim), RAD_INT("gqa", 1),
                                    RAD_INT("causal", 0), RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS),
                         {l.query.out, l.key.out, l.value.out}, {l.attn_value});
        l.attention_out = linear(b, n, n.f("%s.self_attention.out_layer", prefix), l.attn_value, dim, dim, group, true);
        for (BlockModulation& mod : l.scales)
            mod.attn_res = residual(b, x, l.attention_out.out, mod.modulation, mod.cross_bias, 2);
        l.ff_input = decl_b(b, n.f("%s.ff_input", prefix), RAD_BF16, {tokens, dim});
        for (BlockModulation& mod : l.scales)
            mod.ff_mod = ada_norm(b, x, l.ff_input, mod.modulation, 3, 6);
        l.ff_in = linear(b, n, n.f("%s.feed_forward.in_layer", prefix), l.ff_input, dim, ff, group, false);
        l.activation = decl_b(b, n.f("%s.gelu", prefix), RAD_BF16, {tokens, ff});
        l.gelu = rw(b, RAD_OP(b, "gelu", RAD_PARAMS(RAD_RANGE("M", 1, tokens), RAD_INT("n", ff),
                      RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {l.ff_in.out}, {l.activation});
        l.ff_out = linear(b, n, n.f("%s.feed_forward.out_layer", prefix), l.activation, ff, dim, group, false);
        for (BlockModulation& mod : l.scales)
            mod.ff_res = residual(b, x, l.ff_out.out, mod.modulation, RAD_NULL_HANDLE, 5);
    }
    m.output_input = decl_b(b, "imagesr.output_input", RAD_BF16, {tokens, dim});
    for (size_t si = 0; si < scales.size(); ++si) {
        OutputModulation& mod = m.scales[si];
        mod.weight = weight(b, n.f("transformer.imagesr_output_mod_x%d", factors[si]),
                            RAD_BF16, {1, 2 * dim}, 51);
        mod.norm = ada_norm(b, x, m.output_input, mod.weight, 0, 2);
    }
    m.output = linear(b, n, "transformer.out_layer.out_layer", m.output_input, dim, 4 * z, 51, true);
    for (size_t si = 0; si < scales.size(); ++si) {
        OutputModulation& mod = m.scales[si];
        mod.correction = rw(b, RAD_OP(b, "imagesr_correct",
                            RAD_PARAMS(RAD_INT("M", tokens), RAD_INT("c", z), RAD_INT("side", patch_side),
                                       RAD_F64("t", scales[si].timestep), RAD_F64("scale", scaling_factor)),
                            RAD_NOWEIGHTS), {m.latent, m.output.out}, {m.updated});
    }
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (ctx->rank || rad_build_slot(ctx) >= RAD_MAX_SLOTS) return RAD_E_INVAL;
    Model& m = models[rad_build_slot(ctx)];
    m = Model{};
    m.updated = decl_b(b, "imagesr.corrected", RAD_BF16, {latent_side * latent_side, z}, RAD_BUF_PERSIST);
    declare_vae(b, m);
    if (!rad_meta_geti(meta, "imagesr.vae_only", 0)) {
        std::array<Scale, factors.size()> scales;
        for (size_t si = 0; si < scales.size(); ++si) {
            const auto factor = factors[si];
            const auto row = rad_meta_geti(meta, m.names.f("transformer.imagesr_timestep_row_x%d", factor), -1);
            const auto timestep = rad_meta_getf(meta, m.names.f("transformer.imagesr_timestep_x%d", factor), 0);
            if (row < 0 || row > std::numeric_limits<int>::max() || !(timestep > 0 && timestep <= 1)) return RAD_E_INVAL;
            scales[si] = {static_cast<int>(row), timestep};
        }
        declare_transformer(b, m, rad_meta_geti(meta, "transformer.num_visual_blocks", 50), scales);
    }
    declare_decoder(b, m);

#ifdef IMAGESR_RESTORATION_DRIVER
    RadRestorationDecl d{tile, 16, m.pixels.buf};
    return rad_declare_restoration(b, &d);
#else
    RadGeneratorDecl d{};
    d.name = "kandinsky-imagesr-fit";
    d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
    d.tmpl_text = "{prompt}";
    d.tmpl_edit = "{prompt}";
    d.pad_token = 0;
    d.min_tokens = 1;
    d.cond_rows = tokens + 1;
    d.rope_hw_scale = 1.0;
    d.ref_shrink_only = 1;
    d.slot_rows = 1;
    d.max_refs = 1;
    d.ref_area = tile * tile;
    d.default_steps = 1;
    d.default_cfg = 1.0;
    d.shift = 1.0;
    d.latent_channels = 4 * z;
    d.latent_scale = 16;
    d.size_multiple = 16;
    d.pixel_channels = 3;
    d.max_tokens = tokens;
    d.default_width = d.default_height = tile;
    d.max_lanes = 1;
    d.image_out = m.rgb;
    return rad_declare_generator(b, &d);
#endif
}

static void issue_linear(RadCtx* c, const Linear& l, rad_buf input) {
    if (l.bias)
        RAD_ISSUE_N(c, l.op, tokens, RAD_B(input), RAD_W(l.w), RAD_W(l.bias), RAD_NONE, RAD_B(l.out));
    else
        RAD_ISSUE_N(c, l.op, tokens, RAD_B(input), RAD_W(l.w), RAD_B(l.out));
}

static void denoise(RadCtx* c, const Model& m, const int32_t* offsets, size_t scale) {
    RAD_ISSUE_N(c, m.pack, tokens, RAD_B(m.latent), RAD_B(m.patches));
    issue_linear(c, m.embed, m.patches);
    const rad_buf x = m.embed.out;
    const RadOperand cu = RAD_P_T2(offsets, RAD_I32, 1, 2);
    for (const Block& l : m.blocks) {
        const BlockModulation& mod = l.scales[scale];
        RAD_ISSUE_N(c, mod.attn_mod, tokens, RAD_B(x), RAD_W(mod.modulation), RAD_B(l.attn_input));
        issue_linear(c, l.query, l.attn_input);
        issue_linear(c, l.key, l.attn_input);
        issue_linear(c, l.value, l.attn_input);
        RAD_ISSUE_N(c, l.rotary, tokens, RAD_B(l.query.out), RAD_B(l.key.out), RAD_W(l.qnorm), RAD_W(l.knorm));
        RAD_ISSUE_N(c, l.attention, tokens, RAD_B(l.query.out), RAD_B(l.key.out), RAD_B(l.value.out), cu, RAD_B(l.attn_value));
        issue_linear(c, l.attention_out, l.attn_value);
        RAD_ISSUE_N(c, mod.attn_res, tokens, RAD_B(l.attention_out.out), RAD_W(mod.modulation), RAD_W(mod.cross_bias), RAD_B(x));
        RAD_ISSUE_N(c, mod.ff_mod, tokens, RAD_B(x), RAD_W(mod.modulation), RAD_B(l.ff_input));
        issue_linear(c, l.ff_in, l.ff_input);
        RAD_ISSUE_N(c, l.gelu, tokens, RAD_B(l.ff_in.out), RAD_B(l.activation));
        issue_linear(c, l.ff_out, l.activation);
        RAD_ISSUE_N(c, mod.ff_res, tokens, RAD_B(l.ff_out.out), RAD_W(mod.modulation), RAD_NONE, RAD_B(x));
    }
    const OutputModulation& mod = m.scales[scale];
    RAD_ISSUE_N(c, mod.norm, tokens, RAD_B(x), RAD_W(mod.weight), RAD_B(m.output_input));
    issue_linear(c, m.output, m.output_input);
    RAD_ISSUE_N(c, mod.correction, tokens, RAD_B(m.latent), RAD_B(m.output.out), RAD_B(m.updated));
}

static void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = models[rad_slot(c)];
    const RadGenBatch* g = batch->gen_b;
    if (!g) {
        rad_step_fail(c, "ImageSR fit requires a tile pass");
        return;
    }
    if (batch->gen == RAD_GEN_PASS_COND && g->n_px == 1 && g->px && g->px_cu) {
        const int64_t h = g->px_h[1], w = g->px_h[2], rows = (h / 8) * (w / 8);
        if (h <= 0 || w <= 0 || h > tile || w > tile || h % 16 || w % 16 ||
            (!m.blocks.empty() && (h != tile || w != tile))) {
            rad_step_fail(c, "ImageSR fit received invalid tile geometry");
            return;
        }
        RAD_ISSUE_N(c, m.enc_bounds, 2, praw(g->px_cu + 1, RAD_I32, 1), RAD_B(m.enc_cu));
        m.encoder.run(c, h, w, RAD_B(m.enc_cu), g->px);
        RAD_ISSUE_N(c, m.mode, rows, bcol(m.moments.buf, 0, z, rows), brows(m.latent, rows));
    } else if (batch->gen == RAD_GEN_PASS_DENOISE && !m.blocks.empty()) {
        const int factor = batch->plugin_words_h ? batch->plugin_words_h[0] : 1;
        const auto scale = std::find(factors.begin(), factors.end(), factor);
        if (scale == factors.end()) {
            rad_step_fail(c, "ImageSR supports scale factors 1, 2 and 4");
            return;
        }
        denoise(c, m, g->img_cu, scale - factors.begin());
    } else if (batch->gen == RAD_GEN_PASS_DECODE) {
        const int64_t h = g->dec_height, w = g->dec_width;
        const rad_buf input = m.blocks.empty() ? m.latent : m.updated;
        RAD_ISSUE_N(c, m.dec_bounds, 2, praw(batch->cu_seqlens + 1, RAD_I32, 1), RAD_B(m.dec_cu));
        m.decoder.run(c, h / 8, w / 8, RAD_B(m.dec_cu), rad_buf_ptr(c, input));
#ifndef IMAGESR_RESTORATION_DRIVER
        RAD_ISSUE_N(c, m.quantise, h * w, brows(m.pixels.buf, h * w), brows(m.rgb, h * w));
#endif
    } else {
        rad_step_fail(c, "ImageSR fit received an unsupported tile pass");
    }
}
static int probe(const RadModelMeta*, RadArchProbe* out) {
    *out = {};
    out->gen_rows = 2 * tokens + 1;
    return RAD_OK;
}
} // namespace imagesr

RAD_ARCH_PROBE(imagesr)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(imagesr, "kandinskyimagesr", "", "0.1", "Kandinsky ImageSR BF16 fit prototype")
