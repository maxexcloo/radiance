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
    const auto* clip = batch->vgen_b;
    if (batch->gen != RAD_GEN_PASS_VDECODE || !clip || clip->chunk || clip->n_chunks != 1) {
        rad_step_fail(c, "SeedVR2 decoder fixture requires one fresh complete clip");
        return;
    }
    const auto& g = clip->geom;
    if (g.lat_frames < 1 || g.lat_h < 1 || g.lat_w < 1 ||
        int64_t(g.lat_h) * g.lat_w > decoders[rad_slot(c)].capacity / g.lat_frames) {
        rad_step_fail(c, "SeedVR2 decoder clip exceeds capacity");
        return;
    }
    if (decode_volume(c, g.lat_frames, g.lat_h, g.lat_w) < 0) return;
    const auto slot = rad_slot(c);
    const auto& decoder = decoders[slot];
    const auto* shape = decoder.levels[2].up.shape;
    if (issue_rgb8(c, slot, int64_t(shape[0]) * shape[1] * shape[2]) < 0) return;
    const auto& up = decoder.levels[1].up;
    const auto rows = int64_t(up.shape[0]) * up.shape[1] * up.shape[2];
    RAD_ISSUE_N(c, captures[slot].copy, rows, brows(up.output, rows), brows(captures[slot].level_one, rows));
}
} // namespace seedvr2_temporal_decoder_fixture
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2_temporal_decoder_fixture, "seedvr2_temporal_decoder_fixture", "", "0.1",
                "SeedVR2 fresh clip latent-to-RGB decoder fixture")
