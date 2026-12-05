#pragma once

#include "../core/gen/flashvsr_turbo_host.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

namespace flashvsr {

// The reference stores one contiguous little-endian BF16 file per first-chunk boundary.
inline void compare_turbo_boundary(const std::filesystem::path& directory, const std::string& name,
                                   TurboBF16 actual, double limit) {
    const auto path = directory / (name + ".bf16");
    if (std::filesystem::file_size(path) != actual.size_bytes())
        throw std::runtime_error("incorrect reference size at " + name);
    std::vector<uint16_t> expected(actual.size());
    if (!std::ifstream(path, std::ios::binary).read(reinterpret_cast<char*>(expected.data()), actual.size_bytes()))
        throw std::runtime_error("reading " + path.string());
    double error = 0, energy = 0, absolute = 0, maximum = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double v = rad_bf16_to_f32(expected[i]);
        const double d = std::abs(rad_bf16_to_f32(actual[i]) - v);
        if (!std::isfinite(d)) throw std::runtime_error("non-finite tensor at " + name);
        absolute += d;
        maximum = std::max(maximum, d);
        error += d * d;
        energy += v * v;
    }
    const double relative = error == 0 ? 0 : std::sqrt(error / energy);
    std::cout << name << " elements=" << actual.size() << " MAE=" << absolute / actual.size()
              << " max=" << maximum << " relative_L2=" << relative << std::endl;
    if (relative > limit) throw std::runtime_error("relative L2 limit exceeded at " + name);
}

} // namespace flashvsr
