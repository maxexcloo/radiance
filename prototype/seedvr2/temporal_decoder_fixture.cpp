// SPDX-License-Identifier: Apache-2.0
#include "vae_decoder.h"

namespace seedvr2_temporal_decoder_fixture {
using namespace seedvr2_vae_decoder_input;

struct Capture {
    rad_buf level_one;
    rad_op copy;
};
static Capture captures[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta*, const RadBuildCtx* ctx) {
    RAD_ARCH_TRY(declare_decoder(b, ctx, true));
    const int slot = rad_build_slot(ctx);
    auto& decoder = decoders[slot];
    RAD_ARCH_TRY(declare_rgb8(b, slot));
    auto& capture = captures[slot];
    const auto cap = decoder.capacity * 8 * 8;
    capture.level_one = decl_b(b, "fixture.level_one", RAD_BF16, {cap, features}, RAD_BUF_PERSIST);
    if (!capture.level_one) return RAD_E_INVAL;
    capture.copy = cast_op(b, cap, features, "bf16", "bf16", decoder.levels[1].up.output, capture.level_one);
    return capture.copy ? RAD_OK : RAD_E_NOKERNEL;
}

static void step(RadCtx* c, const RadBatch* batch) {
    if (decode_fresh_rgb8(c, batch) < 0) return;
    const int slot = rad_slot(c);
    const auto& decoder = decoders[slot];
    const auto& up = decoder.levels[1].up;
    const auto rows = int64_t(up.shape[0]) * up.shape[1] * up.shape[2];
    RAD_ISSUE_N(c, captures[slot].copy, rows, brows(up.output, rows), brows(captures[slot].level_one, rows));
}
} // namespace seedvr2_temporal_decoder_fixture
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2_temporal_decoder_fixture, "seedvr2_temporal_decoder_fixture", "", "0.1",
                "SeedVR2 fresh clip latent-to-RGB decoder fixture")
