// SPDX-License-Identifier: Apache-2.0
#include "vae_encoder.h"

#pragma push_macro("RAD_ARCH_PLUGIN")
#undef RAD_ARCH_PLUGIN
#define RAD_ARCH_PLUGIN(...)
#include "patch_input.cpp"
#pragma pop_macro("RAD_ARCH_PLUGIN")

namespace seedvr2_vae_encoder {
using namespace seedvr2_vae_encode;
static bool conditioned[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    RAD_ARCH_TRY(seedvr2_patch_input::declare(b, meta, ctx));
    const int slot = rad_build_slot(ctx);
    conditioned[slot] = false;
    return seedvr2_vae_encode::declare(b, meta, ctx, seedvr2_patch_input::models[slot].encoded);
}

static void step(RadCtx* c, const RadBatch* batch) {
    const int slot = rad_slot(c);
    if (batch->gen == RAD_GEN_PASS_DENOISE) {
        const auto* tile = batch->gen_b;
        const auto& stem = seedvr2_vae_stem::stems[slot];
        if (!conditioned[slot] || !tile || tile->dec_height != stem.shape[1] || tile->dec_width != stem.shape[2]) {
            rad_step_fail(c, "SeedVR2 input projection requires a matching encoded tile");
            return;
        }
        seedvr2_patch_input::step(c, batch);
        return;
    }
    conditioned[slot] = encode(c, batch) >= 0;
}
} // namespace seedvr2_vae_encoder
RAD_ARCH_PLUGIN(seedvr2_vae_encoder, "seedvr2_vae_encoder", "", "0.1", "SeedVR2 s8 still encoder and 3B input projection")
