// SPDX-License-Identifier: Apache-2.0
#include "vae_blocks.h"

namespace seedvr2_vae_level0 {
static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    return seedvr2_vae::declare_blocks(b, meta, ctx, 1);
}
static void step(RadCtx* c, const RadBatch* batch) { seedvr2_vae::issue_blocks(c, batch, 1); }
}
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2_vae_level0, "seedvr2_vae_level0", "", "0.1", "SeedVR2 causal VAE encoder level zero")
