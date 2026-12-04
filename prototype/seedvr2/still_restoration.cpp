// SPDX-License-Identifier: Apache-2.0
#include "fixed_positive.h"
#include "nadit_block.h"
#include "temporal_sampler.h"
#include "vae.h"
#include "visual_head.h"

namespace seedvr2_restoration {
using namespace rad::arch;

#ifdef SEEDVR2_ONE_BLOCK_FIXTURE
constexpr int blocks = 1;
#else
constexpr int blocks = 32;
#endif

struct Model {
    seedvr2_temporal_sampler::FreshClip clip;
    int max_frames, side;
    seedvr2::FixedPositive positive;
    seedvr2_nadit_block::Stack stack;
    seedvr2_visual_head::VisualHead head;
    rad_buf seed, tile_rgb;
    rad_op copy_rgb;
    uint32_t seed_words[2];
};
static Model models[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    const int slot = rad_build_slot(ctx);
    const auto side = rad_meta_geti(meta, "seedvr2.tile_side", 0);
    if (ctx->world_size != 1 || ctx->rank || slot < 0 || slot >= RAD_MAX_SLOTS ||
        side < 16 || side > 4096 || side % 16) return RAD_E_INVAL;
    const int axis = side / 16;
    const int rows = axis * axis;
    if (ctx->max_tok < rows) return RAD_E_SHAPE;
    auto& m = models[slot];
    const auto frames = rad_meta_geti(meta, "restoration.clip_frames", rad_meta_geti(meta, "seedvr2.clip_frames", 1));
    if (frames < 1 || frames > INT32_MAX) return RAD_E_INVAL;
    m.max_frames = frames;
    m.side = side;
    const bool temporal = frames > 1;
    const int64_t padded = seedvr2_temporal_sampler::padded_length(frames);
    const int64_t latent_frames = 1 + (padded - 1) / 4;
    auto tile = *ctx;
    tile.max_tok = padded * rows;
    if (temporal) RAD_ARCH_TRY(m.clip.declare(b, &tile));
    RAD_ARCH_TRY(seedvr2_vae::declare_vae_bundle(b, meta, &tile, temporal, false));
    if (temporal) RAD_ARCH_TRY(seedvr2_vae_decoder_input::declare_rgb8(b, slot));
    tile.max_tok = rows * latent_frames;
    const auto encoded = seedvr2_vae_encode::tails[slot].encoded;
    RAD_ARCH_TRY(seedvr2_still_sampler::declare_input(b, &tile, encoded));
    RAD_ARCH_TRY(m.positive.declare(b));
    const auto windows = std::max(seedvr2::still_windows(axis, axis, false).shapes.size(),
                                  seedvr2::still_windows(axis, axis, true).shapes.size());
    const auto visual = seedvr2_patch_input::models[slot].output;
    RAD_ARCH_TRY(m.stack.declare(b, 0, blocks, tile.max_tok,
                                tile.max_tok + latent_frames * windows * m.positive.text_rows, visual, m.positive.text));
    RAD_ARCH_TRY(m.head.declare(b, tile.max_tok, m.stack.blocks.back().vid_mlp.updated));
    const auto& decoder = seedvr2_vae_decoder_input::decoders[slot];
    RAD_ARCH_TRY(seedvr2_still_sampler::declare_endpoint(b, &tile, m.head.velocity, decoder.latent));
    // RestorationRequest currently has no seed field. Use the package seed on every tile.
    const uint64_t seed = rad_meta_geti(meta, "seedvr2.seed", 0);
    m.seed_words[0] = static_cast<uint32_t>(seed);
    m.seed_words[1] = static_cast<uint32_t>(seed >> 32);
    m.seed = decl_b(b, "sampler.restoration_seed", RAD_U32, {2}, RAD_BUF_PERSIST);
    if (!m.seed) return RAD_E_INVAL;
    m.tile_rgb = decoder.output.output;
    m.copy_rgb = 0;
    if (temporal) {
        auto& stem = seedvr2_vae_stem::stems[slot];
        stem.tile_copy = seedvr2_vae_stem::tile_copy(b, stem);
        const auto pixels = side * side;
        m.tile_rgb = decl_b(b, "vae.restoration_tile", RAD_BF16, {pixels, 3}, RAD_BUF_PERSIST);
        if (!m.tile_rgb || !stem.tile_copy) return RAD_E_INVAL;
        m.copy_rgb = cast_op(b, pixels, 3, "bf16", "bf16", decoder.output.output, m.tile_rgb);
        if (!m.copy_rgb) return RAD_E_NOKERNEL;
    }
    RadRestorationDecl restoration{static_cast<int>(side), 16, m.tile_rgb};
    return rad_declare_restoration(b, &restoration);
}

static int denoise(RadCtx* c, const RadBatch* batch) {
    auto& m = models[rad_slot(c)];
    auto tile = *batch->gen_b;
    auto seeded = *batch;
    if (!tile.seed) {
        void* device = rad_buf_ptr(c, m.seed);
        RAD_ARCH_TRY(rad_memcpy_async(device, m.seed_words, sizeof(m.seed_words), rad_stream(c)));
        tile.seed = static_cast<uint32_t*>(device);
    }
    seeded.gen_b = &tile;
    RAD_ARCH_TRY(seedvr2_still_sampler::begin(c, &seeded));
    RAD_ARCH_TRY(m.positive.load(c));
    const int h = tile.dec_height / 16, w = tile.dec_width / 16;
    RAD_ARCH_TRY(m.stack.run(c, {1, h, w}));
    RAD_ARCH_TRY(m.head.issue(c, h, w));
    return seedvr2_still_sampler::finish(c, batch);
}

static int video(RadCtx* c, const RadBatch* batch) {
    auto& m = models[rad_slot(c)];
    const auto* v = batch->vgen_b;
    if (m.max_frames == 1 || !v || v->lane || v->n_chunks != 1 || v->chunk) return RAD_E_INVAL;
    if (batch->gen == RAD_GEN_PASS_VENCODE) {
        m.clip.frames = 0;
        m.clip.updated = false;
        if (!v->enc_geom_d || v->enc_geom_d[0] > m.max_frames ||
            v->enc_height > m.side || v->enc_width > m.side) return RAD_E_SHAPE;
        return m.clip.encode(c, batch);
    }
    if (batch->gen == RAD_GEN_PASS_VDECODE) {
        RAD_ARCH_TRY(m.clip.decode(c, batch));
        m.clip.frames = 0;
        m.clip.updated = false;
        return RAD_OK;
    }
    if (m.clip.updated || !m.clip.matches(v) || !v->seed || v->geom.n_text != m.positive.text_rows ||
        batch->n_tok != m.clip.patches() + m.positive.text_rows) return RAD_E_SHAPE;
    RAD_ARCH_TRY(m.clip.condition(c, batch, false));
    RAD_ARCH_TRY(m.positive.load(c));
    const int t = m.clip.latent_frames(), h = m.clip.h / 16, w = m.clip.w / 16;
    RAD_ARCH_TRY(m.stack.run(c, {t, h, w}));
    RAD_ARCH_TRY(m.head.issue(c, h, w, t));
    return m.clip.finish(c);
}

static void step(RadCtx* c, const RadBatch* batch) {
    auto& m = models[rad_slot(c)];
    int status = RAD_E_INVAL;
    if (batch->gen == RAD_GEN_PASS_VENCODE || batch->gen == RAD_GEN_PASS_VSTEP || batch->gen == RAD_GEN_PASS_VDECODE) {
        status = video(c, batch);
    } else if (batch->gen_b) {
        m.clip.frames = 0;
        m.clip.updated = false;
        switch (batch->gen) {
        case RAD_GEN_PASS_COND: status = seedvr2_vae_encode::encode(c, batch); break;
        case RAD_GEN_PASS_DENOISE: status = denoise(c, batch); break;
        case RAD_GEN_PASS_DECODE:
            status = seedvr2_vae_decoder_input::decode(c, batch);
            if (status >= 0 && m.copy_rgb) {
                const int64_t rows = int64_t(batch->gen_b->dec_height) * batch->gen_b->dec_width;
                const auto rgb = seedvr2_vae_decoder_input::decoders[rad_slot(c)].output.output;
                status = RAD_ISSUE_N(c, m.copy_rgb, rows, brows(rgb, rows), brows(m.tile_rgb, rows));
            }
            break;
        }
    }
    if (status < 0) rad_step_fail(c, "SeedVR2 restoration pass failed");
}
} // namespace seedvr2_restoration

extern "C" int64_t rad_arch_encode_geom(int32_t kind, const int64_t* in, int32_t* out, int64_t cap) {
    const auto n = seedvr2_temporal_sampler::encode_geometry(kind, in, out, cap);
    if (n > 0 && out) {
        out[1] = in[1] / 8;
        out[2] = in[2] / 8;
        out[3] = seedvr2::FixedPositive::text_rows;
    }
    return n;
}

RAD_ARCH_MULTI_INSTANCE()
#ifdef SEEDVR2_ONE_BLOCK_FIXTURE
namespace seedvr2_one_block_fixture = seedvr2_restoration;
RAD_ARCH_PLUGIN(seedvr2_one_block_fixture, "seedvr2_one_block_fixture", "", "0.1", "SeedVR2 partial CPU integration fixture")
#else
namespace seedvr2_3b_still = seedvr2_restoration;
RAD_ARCH_PLUGIN(seedvr2_3b_still, "seedvr2_3b_still", "", "0.1", "SeedVR2 3B one-step still restoration")
#endif
