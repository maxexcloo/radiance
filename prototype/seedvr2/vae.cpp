// SPDX-License-Identifier: Apache-2.0
#include "vae_encoder.h"
#include "vae_decoder.h"

namespace seedvr2_still_vae {
using namespace rad::arch;
struct Output {
    rad_buf pixels;
    rad_op pack;
};
static Output outputs[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    RAD_ARCH_TRY(seedvr2_vae_decoder_input::declare(b, meta, ctx));
    const int slot = rad_build_slot(ctx);
    const auto& decoder = seedvr2_vae_decoder_input::decoders[slot];
    // Sampler endpoints are separate persistent BF16 grids, row-major [H/8 * W/8, 16].
    const auto encoded = decl_b(b, "dit.encoded_lq", RAD_BF16, {decoder.capacity, seedvr2_vae_decoder_input::latent_channels}, RAD_BUF_PERSIST);
    if (!encoded) return RAD_E_INVAL;
    RAD_ARCH_TRY(seedvr2_vae_encode::declare(b, meta, ctx, encoded));
    auto& out = outputs[slot];
    const auto rows = seedvr2_vae_stem::stems[slot].capacity;
    out.pixels = decl_b(b, "vae.rgb8", RAD_U8, {rows, 3}, RAD_BUF_PERSIST);
    if (!out.pixels) return RAD_E_INVAL;
    out.pack = rw(b, RAD_OP(b, "to_rgba8", RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", 3),
                  RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {decoder.output.output}, {out.pixels});
    return out.pack ? RAD_OK : RAD_E_NOKERNEL;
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
    const auto& out = outputs[slot];
    const auto rows = int64_t(batch->gen_b->dec_height) * batch->gen_b->dec_width;
    RAD_ISSUE_N(c, out.pack, rows, brows(seedvr2_vae_decoder_input::decoders[slot].output.output, rows),
                brows(out.pixels, rows));
}
} // namespace seedvr2_still_vae
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2_still_vae, "seedvr2_still_vae", "", "0.1", "SeedVR2 s8 still VAE")
