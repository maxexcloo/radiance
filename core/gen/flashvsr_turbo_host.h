#pragma once

#include "rad_plugin.h"

#include <array>
#include <initializer_list>
#include <span>
#include <stdexcept>

namespace flashvsr {

using TurboBF16 = std::span<const uint16_t>;

inline const std::array<uint16_t, 256>& turbo_rgb_bf16() {
    static const auto table = [] {
        std::array<uint16_t, 256> values{};
        for (int i = 0; i < 256; ++i) values[i] = rad_f32_to_bf16(i / 127.5f - 1.f);
        return values;
    }();
    return table;
}

struct TurboProjection {
    TurboBF16 weight, bias; // Contiguous [out, in] and [out].
};

inline void launch_turbo_host(RadLaunchFn op, std::initializer_list<RadTensor> operands,
                              std::initializer_list<RadParam> params) {
    RadArgs args{};
    args.t = operands.begin();
    args.n_t = int(operands.size());
    args.p = params.begin();
    args.n_p = int(params.size());
    args.world_size = 1;
    if (!op || op(&args, nullptr) != RAD_OK)
        throw std::runtime_error("FlashVSR+ host kernel failed");
}

inline RadTensor turbo_matrix(TurboBF16 data, int rows) {
    const auto cols = int64_t(data.size() / rows);
    return {const_cast<uint16_t*>(data.data()), RAD_BF16, 2, {rows, cols}, {cols, 1}};
}

inline RadTensor turbo_vector(TurboBF16 data) {
    return {const_cast<uint16_t*>(data.data()), RAD_BF16, 1, {int64_t(data.size())}, {1}};
}

inline void turbo_project(RadLaunchFn gemm, const TurboProjection& p,
                          TurboBF16 source, std::span<uint16_t> out, int rows,
                          const char* act = "none", TurboBF16 residual = {}) {
    const auto in_dim = source.size() / rows, out_dim = out.size() / rows;
    if (p.weight.size() != in_dim * out_dim || p.bias.size() != out_dim)
        throw std::invalid_argument("invalid FlashVSR+ projection dimensions");
    launch_turbo_host(gemm, {turbo_matrix(source, rows), turbo_matrix(p.weight, int(out_dim)), turbo_vector(p.bias),
                              residual.empty() ? RadTensor{} : turbo_matrix(residual, rows), turbo_matrix(out, rows)},
           {RAD_INT("M", rows), RAD_INT("N", out_dim), RAD_INT("K", in_dim),
            RAD_STR("dtype", "bf16"), RAD_STR("act", act)});
}

} // namespace flashvsr
