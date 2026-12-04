// SPDX-License-Identifier: Apache-2.0
#include "vae.h"

namespace seedvr2_temporal_vae_fixture {
static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    return seedvr2_vae::declare_vae_bundle(b, meta, ctx, true);
}

static void step(RadCtx* c, const RadBatch* batch) {
    if (batch->gen == RAD_GEN_PASS_VENCODE) {
        seedvr2_vae_encode::encode(c, batch);
        return;
    }
    seedvr2_vae_decoder_input::decode_fresh_rgb8(c, batch);
}
} // namespace seedvr2_temporal_vae_fixture
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2_temporal_vae_fixture, "seedvr2_temporal_vae_fixture", "", "0.1",
                "SeedVR2 fresh RGB clip VAE fixture")
