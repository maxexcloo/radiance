// SPDX-License-Identifier: Apache-2.0
#include "vae_decoder.h"

namespace seedvr2_vae_decoder_input {
static void step(RadCtx* c, const RadBatch* batch) { decode(c, batch); }
}
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2_vae_decoder_input, "seedvr2_vae_decoder_input", "", "0.1", "SeedVR2 s8 still decoder")
