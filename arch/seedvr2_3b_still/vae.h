// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "vae_encoder.h"
#include "vae_decoder.h"

namespace seedvr2_vae {
static int declare_vae_bundle(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx, bool temporal, bool pack_rgb8 = true) {
    RAD_ARCH_TRY(seedvr2_vae_decoder_input::declare_decoder(b, ctx, temporal,
                                                         pack_rgb8 ? RAD_BUF_TRANSIENT : RAD_BUF_PERSIST));
    const int slot = rad_build_slot(ctx);
    const auto& decoder = seedvr2_vae_decoder_input::decoders[slot];
    // Encoder and sampler endpoints are separate BF16 grids with channels innermost.
    const auto encoded = decl_b(b, "dit.encoded_lq", RAD_BF16, {decoder.capacity, seedvr2_vae_decoder_input::latent_channels}, RAD_BUF_PERSIST);
    if (!encoded) return RAD_E_INVAL;
    RAD_ARCH_TRY(seedvr2_vae_encode::declare(b, meta, ctx, encoded, temporal));
    return pack_rgb8 ? seedvr2_vae_decoder_input::declare_rgb8(b, slot) : RAD_OK;
}

} // namespace seedvr2_vae
