// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "patch_input.h"

namespace seedvr2_still_sampler {
using namespace rad::arch;
using seedvr2_patch_input::latent_channels;

struct Sampler {
    rad_buf control, timestep, minus_one, velocity, denoised;
    rad_op draw, time, coefficient, update;
    int32_t host_control[4];
};
static Sampler samplers[RAD_MAX_SLOTS];

// These declarations bracket the NaDiT graph. At the default zero augmentation the source
// latent is copied unchanged into [noise, encoded LQ, 1]; the unused augmentation draw is omitted.
static int declare_input(RadBuilder* b, const RadBuildCtx* ctx, rad_buf encoded) {
    RAD_ARCH_TRY(seedvr2_patch_input::declare(b, ctx, encoded));
    const int slot = rad_build_slot(ctx);
    auto& s = samplers[slot];
    const auto& p = seedvr2_patch_input::models[slot];
    const int64_t rows = 4 * p.capacity;
    s.control = decl_b(b, "sampler.draw_control", RAD_I32, {4}, RAD_BUF_PERSIST);
    s.timestep = decl_b(b, "dit.timestep", RAD_BF16, {1}, RAD_BUF_PERSIST);
    if (!s.control || !s.timestep) return RAD_E_INVAL;
    // generation_phases.py at f7362118 resets the seed and calls torch.randn_like on the
    // compute device. Radiance draws its own Philox stream; arithmetic parity uses shared noise.
    s.draw = rw(b, RAD_OP(b, "randn_lanes", RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", latent_channels),
                RAD_INT("stride", rows), RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {s.control}, {p.noise});
    // The distilled runner sets steps=1. Its sole uniform trailing timestep is schedule.T.
    s.time = rw(b, RAD_OP(b, "fill", RAD_PARAMS(RAD_INT("M", 1), RAD_INT("n", 1), RAD_STR("dtype", "bf16"),
                RAD_F64("value", 1000.0)), RAD_NOWEIGHTS), {}, {s.timestep});
    return s.draw && s.time ? RAD_OK : RAD_E_NOKERNEL;
}

static int declare_endpoint(RadBuilder* b, const RadBuildCtx* ctx, rad_buf velocity, rad_buf denoised) {
    const int slot = rad_build_slot(ctx);
    auto& s = samplers[slot];
    const auto& p = seedvr2_patch_input::models[slot];
    const int64_t rows = 4 * p.capacity;
    s.velocity = velocity; // NaDiT vid_sample in raster [T*H*W, 16] order after unpatching.
    s.denoised = denoised;
    s.minus_one = decl_b(b, "sampler.velocity_coefficient", RAD_BF16, {rows, 1});
    if (!s.minus_one || !velocity || !denoised) return RAD_E_INVAL;
    s.coefficient = rw(b, RAD_OP(b, "fill", RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", 1),
                       RAD_STR("dtype", "bf16"), RAD_F64("value", -1.0)), RAD_NOWEIGHTS), {}, {s.minus_one});
    // Euler returns the v_lerp clean endpoint: A(1000)=0, B(1000)=1, x0 = x_t - v.
    s.update = rw(b, RAD_OP(b, "scale_rows", RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", latent_channels),
                  RAD_STR("act", "none"), RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS),
                  {velocity, s.minus_one, p.noise}, {denoised});
    return s.coefficient && s.update ? RAD_OK : RAD_E_NOKERNEL;
}

static int draw_noise(RadCtx* c, int32_t rows, const uint32_t* seed) {
    if (!seed) return rad_step_fail(c, "SeedVR2 noise requires a 64-bit seed");
    const auto slot = rad_slot(c);
    auto& s = samplers[slot];
    const auto& p = seedvr2_patch_input::models[slot];
    s.host_control[0] = RAD_GEN_F_FIRST;
    s.host_control[1] = 0;    // one source, lane zero
    s.host_control[2] = 0;
    s.host_control[3] = rows;
    auto* control = static_cast<int32_t*>(rad_buf_ptr(c, s.control));
    if (rad_memcpy_async(control, s.host_control, sizeof(s.host_control), rad_stream(c)) < 0)
        return rad_step_fail(c, "SeedVR2 sampler control upload failed");
    return RAD_ISSUE_N(c, s.draw, rows, praw(control, RAD_I32, 1), praw(seed, RAD_U32, 2),
                       praw(control + 1, RAD_I32, 1), praw(control + 2, RAD_I32, 2), RAD_B(p.noise));
}

static int issue_timestep(RadCtx* c) {
    const auto& s = samplers[rad_slot(c)];
    return RAD_ISSUE_N(c, s.time, 1, RAD_B(s.timestep));
}

static int condition(RadCtx* c, const RadBatch* batch) {
    RAD_ARCH_TRY(seedvr2_patch_input::project(c, batch));
    return issue_timestep(c);
}

static int begin(RadCtx* c, const RadBatch* batch) {
    RAD_ARCH_TRY(seedvr2_patch_input::validate(c, batch));
    RAD_ARCH_TRY(draw_noise(c, 4 * batch->n_tok, batch->gen_b->seed));
    return condition(c, batch);
}

static int finish_volume(RadCtx* c, int64_t rows) {
    const auto slot = rad_slot(c);
    const auto& s = samplers[slot];
    const auto& p = seedvr2_patch_input::models[slot];
    RAD_ARCH_TRY(RAD_ISSUE_N(c, s.coefficient, rows, brows(s.minus_one, rows)));
    return RAD_ISSUE_N(c, s.update, rows, brows(s.velocity, rows), brows(s.minus_one, rows),
                       brows(p.noise, rows), brows(s.denoised, rows));
}

static int finish(RadCtx* c, const RadBatch* batch) {
    RAD_ARCH_TRY(seedvr2_patch_input::validate(c, batch));
    return finish_volume(c, 4LL * batch->n_tok);
}
} // namespace seedvr2_still_sampler
