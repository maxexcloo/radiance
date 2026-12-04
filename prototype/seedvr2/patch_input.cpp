// SPDX-License-Identifier: Apache-2.0
#include "patch_input.h"

namespace seedvr2_patch_input {
static int declare(RadBuilder* b, const RadModelMeta*, const RadBuildCtx* ctx) { return declare(b, ctx, 0); }
static void step(RadCtx* c, const RadBatch* batch) {
    project(c, batch);
}
}
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2_patch_input, "seedvr2_3b_patch_input", "", "0.1", "SeedVR2 3B input projection")
