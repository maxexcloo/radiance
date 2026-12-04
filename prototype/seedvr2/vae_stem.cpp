// SPDX-License-Identifier: Apache-2.0
#include "vae_stem.h"

namespace seedvr2_vae_stem {
static void step(RadCtx* c, const RadBatch* batch) { encode(c, batch); }
}

RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2_vae_stem, "seedvr2_vae_stem", "", "0.1", "SeedVR2 causal VAE input convolution")
