// SPDX-License-Identifier: Apache-2.0
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <rad_abi_layout.h>
#include <rad_plugin.h>

#include <cstring>

namespace {
using Bf16 = hip_bfloat16;
constexpr int channels = 2560, features = 132, threads = 128, wave = 32;

// Each wave reads one contiguous weight row, including the four features after lane 127.
__global__ void project(const Bf16* x, const Bf16* weights, const void* bias, const Bf16* residual,
                        Bf16* output, int64_t x_pitch, int64_t w_pitch, int64_t b_pitch,
                        int64_t r_pitch, int64_t y_pitch, bool float_bias, int activation) {
    constexpr int tiles = channels / (threads / wave);
    const int n = blockIdx.x % tiles * (threads / wave) + threadIdx.x / wave;
    const int lane = threadIdx.x % wave;
    const int m = blockIdx.x / tiles;
    float sum = 0;
    for (int k = lane; k < features; k += wave)
        sum = fmaf(float(x[m * x_pitch + k]), float(weights[n * w_pitch + k]), sum);
    for (int offset = wave / 2; offset; offset /= 2)
        sum += __shfl_down(sum, offset, wave);
    if (lane == 0) {
        const float b = float_bias ? static_cast<const float*>(bias)[n * b_pitch]
                                   : float(static_cast<const Bf16*>(bias)[n * b_pitch]);
        Bf16 result(sum + b);
        const float t = float(result);
        if (activation == 1) result = Bf16(0.5f * t * (1.0f + erff(t * 0.70710678118654752f)));
        if (activation == 2) result = Bf16(0.5f * t * (1.0f + tanhf(0.7978845608028654f *
                                                                   (t + 0.044715f * t * t * t))));
        if (residual) result = Bf16(float(result) + float(residual[m * r_pitch + n]));
        output[m * y_pitch + n] = result;
    }
}

bool matrix(const RadTensor& t, int64_t rows, int cols) {
    return t.data && t.dtype == RAD_BF16 && t.rank == 2 && t.shape[0] >= rows && t.shape[1] == cols &&
           t.stride[0] >= cols && t.stride[1] == 1;
}

int launch(const RadArgs* args, RadStream stream) {
    if (!args || args->n_t != 5) return RAD_E_INVAL;
    const auto& x = args->t[0];
    const auto& w = args->t[1];
    const auto& b = args->t[2];
    const auto& r = args->t[3];
    const auto& y = args->t[4];
    const auto m = y.shape[0];
    if (m < 1 || m > 65536 || !matrix(x, m, features) || !matrix(w, channels, features) ||
        !matrix(y, m, channels) || (r.data && !matrix(r, m, channels)) ||
        !b.data || b.rank != 1 || b.shape[0] != channels || b.stride[0] <= 0 ||
        (b.dtype != RAD_BF16 && b.dtype != RAD_F32)) return RAD_E_SHAPE;
    const char* act = rad_args_gets_or(args, "act", "none");
    int activation = 0;
    if (!std::strcmp(act, "gelu")) activation = 1;
    else if (!std::strcmp(act, "gelu_tanh")) activation = 2;
    else if (std::strcmp(act, "none")) return RAD_E_UNSUPPORTED;
    hipLaunchKernelGGL(project, dim3(static_cast<unsigned>(m) * (channels / (threads / wave))), dim3(threads),
                       0, (hipStream_t)stream, static_cast<const Bf16*>(x.data), static_cast<const Bf16*>(w.data),
                       b.data, static_cast<const Bf16*>(r.data), static_cast<Bf16*>(y.data), x.stride[0],
                       w.stride[0], b.stride[0], r.stride[0], y.stride[0], b.dtype == RAD_F32, activation);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

constexpr RadConstraint geometry[] = {RAD_CGE("M", 1), RAD_CLE("M", 65536), RAD_CEQ("K", features),
                                      RAD_CEQ("N", channels), RAD_CIN("dtype", "bf16")};
constexpr RadKernelInfo row = {
    .name = "seedvr2_patch_bf16", .op = "gemm_nt_bias", .family = "gemm",
    .computes = "Biased BF16 projection of 2x2 SeedVR2 conditioning patches",
    .shape = "M rows of 132 features projected to 2560 channels", .dtypes = "bf16, fp32 accumulator",
    .domain = RAD_DOMAIN_DEVICE, .constraints = geometry, .n_constraints = 5, .launch = launch,
};
} // namespace

extern "C" uint32_t rad_plugin_abi_version() { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info() {
    static constexpr RadPluginInfo info{RAD_PLUGIN_KERNEL, "seedvr2_gfx1201", "0.1",
                                        "SeedVR2 patch projection", "gfx1201"};
    return &info;
}
extern "C" int rad_kernel_count() { return 1; }
extern "C" const RadKernelInfo* rad_kernel_at(int i) { return i == 0 ? &row : nullptr; }
extern "C" int rad_kernel_schema_count() { return 0; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int) { return nullptr; }
