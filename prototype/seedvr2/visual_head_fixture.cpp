// SPDX-License-Identifier: Apache-2.0
#include "still_sampler.h"
#include "vae.h"
#include "visual_head.h"

namespace seedvr2_visual_head_fixture {
using namespace rad::arch;
static seedvr2_visual_head::VisualHead heads[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    RAD_ARCH_TRY(seedvr2_still_vae::declare(b, meta, ctx));
    const int slot = rad_build_slot(ctx);
    RAD_ARCH_TRY(seedvr2_still_sampler::declare_input(b, ctx, seedvr2_vae_encode::tails[slot].encoded));
    const auto hidden = decl_b(b, "fixture.post_transformer", RAD_BF16, {ctx->max_tok, 2560}, RAD_BUF_PERSIST);
    RAD_ARCH_TRY(heads[slot].declare(b, ctx->max_tok, hidden));
    return seedvr2_still_sampler::declare_endpoint(b, ctx, heads[slot].velocity,
                                                   seedvr2_vae_decoder_input::decoders[slot].latent);
}

static void step(RadCtx* c, const RadBatch* batch) {
    if (batch->gen != RAD_GEN_PASS_DENOISE) {
        seedvr2_still_vae::step(c, batch);
        return;
    }
    // The fixture provides the post-block hidden states and shared noise at their real graph boundaries.
    if (seedvr2_still_sampler::condition(c, batch) < 0) return;
    const auto* tile = batch->gen_b;
    if (heads[rad_slot(c)].issue(c, tile->dec_height / 16, tile->dec_width / 16) < 0) return;
    seedvr2_still_sampler::finish(c, batch);
}
} // namespace seedvr2_visual_head_fixture
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2_visual_head_fixture, "seedvr2_visual_head_fixture", "", "0.1", "SeedVR2 final visual head fixture")
