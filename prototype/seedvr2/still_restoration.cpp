// SPDX-License-Identifier: Apache-2.0
#include "fixed_positive.h"
#include "nadit_block.h"
#include "still_sampler.h"
#include "vae.h"
#include "visual_head.h"

namespace seedvr2_restoration {
using namespace rad::arch;

#ifdef SEEDVR2_ONE_BLOCK_FIXTURE
constexpr int blocks = 1;
#else
constexpr int blocks = 32;
#endif

struct Still {
    seedvr2::FixedPositive positive;
    seedvr2_nadit_block::Stack stack;
    seedvr2_visual_head::VisualHead head;
    rad_buf seed;
    uint32_t seed_words[2];
};
static Still models[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    const int slot = rad_build_slot(ctx);
    const auto side = rad_meta_geti(meta, "seedvr2.tile_side", 0);
    if (ctx->world_size != 1 || ctx->rank || slot < 0 || slot >= RAD_MAX_SLOTS ||
        side < 16 || side > 4096 || side % 16) return RAD_E_INVAL;
    const int axis = side / 16;
    const int rows = axis * axis;
    if (ctx->max_tok < rows) return RAD_E_SHAPE;
    // The driver supplies a fixed square tile. VAE buffers use pixel capacity, while
    // joint attention additionally repeats all 58 text tokens for every spatial window.
    auto tile = *ctx;
    tile.max_tok = rows;
    RAD_ARCH_TRY(seedvr2_vae::declare_vae_bundle(b, meta, &tile, false, false));
    auto& m = models[slot];
    const auto encoded = seedvr2_vae_encode::tails[slot].encoded;
    RAD_ARCH_TRY(seedvr2_still_sampler::declare_input(b, &tile, encoded));
    RAD_ARCH_TRY(m.positive.declare(b));
    const auto windows = std::max(seedvr2::still_windows(axis, axis, false).shapes.size(),
                                  seedvr2::still_windows(axis, axis, true).shapes.size());
    const auto visual = seedvr2_patch_input::models[slot].output;
    RAD_ARCH_TRY(m.stack.declare(b, 0, blocks, rows, rows + windows * m.positive.text_rows, visual, m.positive.text));
    RAD_ARCH_TRY(m.head.declare(b, rows, m.stack.blocks.back().vid_mlp.updated));
    const auto& decoder = seedvr2_vae_decoder_input::decoders[slot];
    RAD_ARCH_TRY(seedvr2_still_sampler::declare_endpoint(b, &tile, m.head.velocity, decoder.latent));
    // RestorationRequest currently has no seed field. Use the package seed on every tile.
    const uint64_t seed = rad_meta_geti(meta, "seedvr2.seed", 0);
    m.seed_words[0] = static_cast<uint32_t>(seed);
    m.seed_words[1] = static_cast<uint32_t>(seed >> 32);
    m.seed = decl_b(b, "sampler.restoration_seed", RAD_U32, {2}, RAD_BUF_PERSIST);
    if (!m.seed) return RAD_E_INVAL;
    RadRestorationDecl restoration{static_cast<int>(side), 16, decoder.output.output};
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
    RAD_ARCH_TRY(m.stack.run(c, h, w));
    RAD_ARCH_TRY(m.head.issue(c, h, w));
    return seedvr2_still_sampler::finish(c, batch);
}

static void step(RadCtx* c, const RadBatch* batch) {
    int status = RAD_E_INVAL;
    if (batch->gen_b) {
        switch (batch->gen) {
        case RAD_GEN_PASS_COND: status = seedvr2_vae_encode::encode(c, batch); break;
        case RAD_GEN_PASS_DENOISE: status = denoise(c, batch); break;
        case RAD_GEN_PASS_DECODE: status = seedvr2_vae_decoder_input::decode(c, batch); break;
        }
    }
    if (status < 0) rad_step_fail(c, "SeedVR2 still restoration pass failed");
}
} // namespace seedvr2_restoration

RAD_ARCH_MULTI_INSTANCE()
#ifdef SEEDVR2_ONE_BLOCK_FIXTURE
namespace seedvr2_one_block_fixture = seedvr2_restoration;
RAD_ARCH_PLUGIN(seedvr2_one_block_fixture, "seedvr2_one_block_fixture", "", "0.1", "SeedVR2 partial CPU integration fixture")
#else
namespace seedvr2_3b_still = seedvr2_restoration;
RAD_ARCH_PLUGIN(seedvr2_3b_still, "seedvr2_3b_still", "", "0.1", "SeedVR2 3B one-step still restoration")
#endif
