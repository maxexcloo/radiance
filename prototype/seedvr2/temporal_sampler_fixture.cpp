// SPDX-License-Identifier: Apache-2.0
#include "temporal_sampler.h"
#include "visual_head.h"

namespace seedvr2_temporal_sampler_fixture {
using namespace rad::arch;
namespace sampler = seedvr2_still_sampler;

struct Fixture {
    seedvr2_temporal_sampler::FreshClip clip;
    seedvr2_visual_head::VisualHead head;
    rad_buf projected;
    rad_op capture;
    bool streamed, awaiting_hidden;
};
static Fixture fixtures[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    const int slot = rad_build_slot(ctx);
    if (ctx->rank || ctx->world_size != 1 || slot < 0 || slot >= RAD_MAX_SLOTS) return RAD_E_INVAL;
    auto& f = fixtures[slot];
    f.streamed = rad_meta_geti(meta, "fixture.stream_transformer", 0) == 1;
    f.awaiting_hidden = false;
    RAD_ARCH_TRY(f.clip.declare(b, ctx));
    RAD_ARCH_TRY(seedvr2_vae::declare_vae_bundle(b, meta, ctx, true));
    RAD_ARCH_TRY(sampler::declare_input(b, ctx, seedvr2_vae_encode::tails[slot].encoded));
    const auto& p = seedvr2_patch_input::models[slot];
    constexpr int dim = seedvr2_patch_input::hidden;
    f.projected = decl_b(b, "fixture.projected", RAD_BF16, {p.capacity, dim}, RAD_BUF_PERSIST);
    const auto supplied = decl_b(b, "fixture.post_transformer", RAD_BF16, {p.capacity, dim}, RAD_BUF_PERSIST);
    if (!f.projected || !supplied) return RAD_E_INVAL;
    f.capture = cast_op(b, p.capacity, dim, "bf16", "bf16", p.output, f.projected);
    if (!f.capture) return RAD_E_NOKERNEL;
    RAD_ARCH_TRY(f.head.declare(b, p.capacity, supplied));
    return sampler::declare_endpoint(b, ctx, f.head.velocity, seedvr2_vae_decoder_input::decoders[slot].latent);
}

static void step(RadCtx* c, const RadBatch* batch) {
    auto& f = fixtures[rad_slot(c)];
    if (batch->gen == RAD_GEN_PASS_VENCODE) {
        f.awaiting_hidden = false;
        f.clip.encode(c, batch);
    } else if (batch->gen == RAD_GEN_PASS_VSTEP) {
        if (!f.awaiting_hidden) {
            // A null seed selects the shared numerical fixture noise.
            if (f.clip.condition(c, batch, batch->vgen_b && !batch->vgen_b->seed) < 0) return;
            const auto rows = f.clip.patches();
            if (RAD_ISSUE_N(c, f.capture, rows, brows(seedvr2_patch_input::models[rad_slot(c)].output, rows),
                            brows(f.projected, rows)) < 0) return;
            if (f.streamed) {
                // The host runs each trained transformer shard before resuming this same timestep.
                f.awaiting_hidden = true;
                return;
            }
        } else {
            const auto* clip = batch->vgen_b;
            if (!f.clip.matches(clip) || clip->step || clip->n_steps != 1) {
                rad_step_fail(c, "SeedVR2 streamed head requires the prepared clip and timestep");
                return;
            }
        }
        if (f.head.issue(c, f.clip.h / 16, f.clip.w / 16, f.clip.latent_frames()) < 0) return;
        if (f.clip.finish(c) >= 0) f.awaiting_hidden = false;
    } else {
        f.clip.decode(c, batch);
    }
}
} // namespace seedvr2_temporal_sampler_fixture
extern "C" int64_t rad_arch_encode_geom(int32_t kind, const int64_t* in, int32_t* out, int64_t cap) {
    return seedvr2_temporal_sampler::encode_geometry(kind, in, out, cap);
}

RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2_temporal_sampler_fixture, "seedvr2_temporal_sampler_fixture", "", "0.1",
                "SeedVR2 one-step fresh clip sampler fixture")
