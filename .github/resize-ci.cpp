#include "mm/imaging.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <thread>

int main() {
    rad::mm::FrameRGBA source;
    source.w = 2048;
    source.h = 1536;
    source.rgba.resize(size_t(source.w) * source.h * 4);
    std::mt19937_64 rng(7);
    rng.discard(4 << 20);
    for (auto& byte : source.rgba) byte = static_cast<uint8_t>(rng());
    rad::mm::FrameRGBA output;
    double best = 1e9;
    for (int i = 0; i < 3; ++i) {
        const auto start = std::chrono::steady_clock::now();
        rad::mm::resize_lanczos_rgba(source, 512, 384, &output);
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    if (output.w != 512 || output.h != 384 || output.rgba.size() != 512u * 384 * 4) return 1;
    uint64_t hash = 14695981039346656037ull;
    for (const auto byte : output.rgba) hash = (hash ^ byte) * 1099511628211ull;
    std::printf("threads=%u resize_ms=%.3f rgba_hash=%016llx\n", std::thread::hardware_concurrency(), best, static_cast<unsigned long long>(hash));
}
