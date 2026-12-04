// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "vae_encoder.h"
#include "vae_decoder.h"

namespace seedvr2_still_vae {
using namespace rad::arch;
static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    RAD_ARCH_TRY(seedvr2_vae_decoder_input::declare(b, meta, ctx));
    const int slot = rad_build_slot(ctx);
    const auto& decoder = seedvr2_vae_decoder_input::decoders[slot];
    // Sampler endpoints are separate persistent BF16 grids, row-major [H/8 * W/8, 16].
    const auto encoded = decl_b(b, "dit.encoded_lq", RAD_BF16, {decoder.capacity, seedvr2_vae_decoder_input::latent_channels}, RAD_BUF_PERSIST);
    if (!encoded) return RAD_E_INVAL;
    RAD_ARCH_TRY(seedvr2_vae_encode::declare(b, meta, ctx, encoded));
    return seedvr2_vae_decoder_input::declare_rgb8(b, slot);
}

static void step(RadCtx* c, const RadBatch* batch) {
    if (batch->gen == RAD_GEN_PASS_COND) {
        seedvr2_vae_encode::encode(c, batch);
        return;
    }
    if (batch->gen != RAD_GEN_PASS_DECODE) {
        rad_step_fail(c, "SeedVR2 still VAE accepts COND and DECODE passes");
        return;
    }
    if (seedvr2_vae_decoder_input::decode(c, batch) < 0) return;
    const auto slot = rad_slot(c);
    const auto rows = int64_t(batch->gen_b->dec_height) * batch->gen_b->dec_width;
    seedvr2_vae_decoder_input::issue_rgb8(c, slot, rows);
}
} // namespace seedvr2_still_vae
