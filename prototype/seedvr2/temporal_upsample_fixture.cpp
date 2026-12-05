// SPDX-License-Identifier: Apache-2.0
#include "vae_upsample.h"

namespace seedvr2_temporal_upsample_fixture {
using namespace seedvr2_vae;

struct Stage {
    Upsample up;
    rad_buf input, grid;
    int64_t capacity;
    int32_t shape[3];
};
static Stage stages[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta*, const RadBuildCtx* ctx) {
    const int slot = rad_build_slot(ctx);
    if (ctx->rank || ctx->world_size != 1 || slot < 0 || slot >= RAD_MAX_SLOTS) return RAD_E_INVAL;
    auto& s = stages[slot];
    s.capacity = ctx->max_tok;
    if (s.capacity < 1 || s.capacity > 0xffff0000LL / (8 * 512 * 2)) return RAD_E_SHAPE;
    s.grid = decl_b(b, "fixture.grid", RAD_I32, {3}, RAD_BUF_PERSIST);
    s.input = decl_b(b, "fixture.up_input", RAD_BF16, {s.capacity, 512}, RAD_BUF_PERSIST);
    if (!s.grid || !s.input) return RAD_E_INVAL;
    auto features = s.input;
    return declare_upsample(b, s.up, "vae.decoder.up_blocks.0.upsamplers.0", 512, s.capacity, s.grid, features, 2);
}

static void step(RadCtx* c, const RadBatch* batch) {
    auto& s = stages[rad_slot(c)];
    if (batch->gen != RAD_GEN_PASS_VDECODE || !batch->vgen_b ||
        batch->vgen_b->chunk != 0 || batch->vgen_b->n_chunks != 1) {
        rad_step_fail(c, "SeedVR2 temporal fixture requires one complete decoder feature volume");
        return;
    }
    const auto& g = batch->vgen_b->geom;
    if (g.lat_frames < 1 || g.lat_h < 1 || g.lat_w < 1 ||
        int64_t(g.lat_h) * g.lat_w > s.capacity / g.lat_frames) {
        rad_step_fail(c, "SeedVR2 decoder feature volume exceeds capacity");
        return;
    }
    s.shape[0] = g.lat_frames;
    s.shape[1] = g.lat_h;
    s.shape[2] = g.lat_w;
    if (rad_memcpy_async(rad_buf_ptr(c, s.grid), s.shape, sizeof(s.shape), rad_stream(c)) < 0) {
        rad_step_fail(c, "SeedVR2 temporal feature grid upload failed");
        return;
    }
    auto features = s.input;
    issue_upsample(c, s.up, s.grid, g.lat_h, g.lat_w, features, g.lat_frames);
}
} // namespace seedvr2_temporal_upsample_fixture
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2_temporal_upsample_fixture, "seedvr2_temporal_upsample_fixture", "", "0.1",
                "SeedVR2 fresh clip decoder upsample fixture")
