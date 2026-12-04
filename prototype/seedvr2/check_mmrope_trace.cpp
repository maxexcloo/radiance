// SPDX-License-Identifier: Apache-2.0
// Extend the trace executable with the mapped coefficient plane supplied by the CPU fixture.
#include <rad_runtime.h>
#include <cstdio>
#ifdef SEEDVR2_STACK_TRACE
#include <cstdlib>
#include <cstring>

extern "C" long long rad_meta_geti(const RadModelMeta*, const char* key, long long fallback) {
    const char* value = nullptr;
    if (!std::strcmp(key, "seedvr2.first_block")) value = std::getenv("SEEDVR2_FIRST_BLOCK");
    if (!std::strcmp(key, "seedvr2.block_count")) value = std::getenv("SEEDVR2_BLOCK_COUNT");
    return value ? std::atoi(value) : fallback;
}
#endif

extern "C" void* rad_weight_ptr(RadCtx*, rad_weight w) {
    static float table[128][42];
#ifdef SEEDVR2_STACK_TRACE
    std::printf("lookup\t%u\n", w);
#else
    if (w != 1) return nullptr;
#endif
    if (std::fread(table, sizeof(table), 1, stdin) != 1) return nullptr;
    return table;
}

extern "C" int rad_stream_sync(RadStream) { return RAD_OK; }
