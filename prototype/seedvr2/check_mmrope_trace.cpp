// SPDX-License-Identifier: Apache-2.0
// Extend the trace executable with the mapped coefficient plane supplied by the CPU fixture.
#include <rad_runtime.h>
#include <cstdio>

extern "C" void* rad_weight_ptr(RadCtx*, rad_weight w) {
    static float table[128][42];
    if (w != 1 || std::fread(table, sizeof(table), 1, stdin) != 1) return nullptr;
    return table;
}

extern "C" int rad_stream_sync(RadStream) { return RAD_OK; }
