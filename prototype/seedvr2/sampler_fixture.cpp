// SPDX-License-Identifier: Apache-2.0
// Explicit host fixture: only this plugin substitutes a supplied velocity for NaDiT.
#include "still_sampler.h"
#include "vae.h"

namespace seedvr2_sampler_fixture {
using namespace rad::arch;
namespace sampler = seedvr2_still_sampler;
struct Capture { rad_buf hidden; rad_op copy; };
static Capture captures[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    RAD_ARCH_TRY(seedvr2_still_vae::declare(b, meta, ctx));
    const int slot = rad_build_slot(ctx);
    const auto& decoder = seedvr2_vae_decoder_input::decoders[slot];
    RAD_ARCH_TRY(sampler::declare_input(b, ctx, seedvr2_vae_encode::tails[slot].encoded));
    auto& capture = captures[slot];
    const auto& p = seedvr2_patch_input::models[slot];
    capture.hidden = decl_b(b, "fixture.hidden", RAD_BF16, {p.capacity, seedvr2_patch_input::hidden}, RAD_BUF_PERSIST);
    if (!capture.hidden) return RAD_E_INVAL;
    capture.copy = cast_op(b, p.capacity, seedvr2_patch_input::hidden, "bf16", "bf16", p.output, capture.hidden);
    if (!capture.copy) return RAD_E_NOKERNEL;
    const auto v = decl_b(b, "fixture.vid_sample", RAD_BF16, {decoder.capacity, 16}, RAD_BUF_PERSIST);
    return sampler::declare_endpoint(b, ctx, v, decoder.latent);
}

static void step(RadCtx* c, const RadBatch* batch) {
    if (batch->gen != RAD_GEN_PASS_DENOISE) {
        seedvr2_still_vae::step(c, batch);
        return;
    }
    const auto* tile = batch->gen_b;
    const auto& stem = seedvr2_vae_stem::stems[rad_slot(c)];
    if (!tile || tile->dec_height != stem.shape[1] || tile->dec_width != stem.shape[2]) {
        rad_step_fail(c, "SeedVR2 sampler fixture requires matching encoder geometry");
        return;
    }
    // A missing seed selects the shared-noise comparison only in this fixture.
    const int status = tile->seed ? sampler::begin(c, batch) : sampler::condition(c, batch);
    if (status < 0) return;
    const auto slot = rad_slot(c);
    const auto& capture = captures[slot];
    const auto rows = batch->n_tok;
    if (RAD_ISSUE_N(c, capture.copy, rows, brows(seedvr2_patch_input::models[slot].output, rows),
                    brows(capture.hidden, rows)) < 0) return;
    sampler::finish(c, batch);
}
} // namespace seedvr2_sampler_fixture
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2_sampler_fixture, "seedvr2_sampler_fixture", "", "0.1", "SeedVR2 one-step sampler fixture")
