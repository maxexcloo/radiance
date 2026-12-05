// SPDX-License-Identifier: Apache-2.0
#include <hip/hip_runtime.h>

#include <rad_plugin.h>

namespace {
constexpr int threads = 128;
using Bf16 = uint16_t;

__device__ float expand(Bf16 value) {
    return __uint_as_float(static_cast<uint32_t>(value) << 16);
}

__device__ Bf16 truncate(float value) {
    const uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7fffffffU) > 0x7f800000U) return (bits >> 16) | 0x40;
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

__device__ int64_t voxel(int64_t row, int sub, int64_t side) {
    return (2 * (row / side) + sub / 2) * (2 * side) + 2 * (row % side) + sub % 2;
}

template<bool correction>
__global__ void layout_kernel(const Bf16* mode, const Bf16* prediction, Bf16* output,
                              int64_t elements, int64_t channels, int64_t side,
                              float scale, float timestep) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const int64_t patch = i / (4 * channels);
    const int sub = i / channels % 4;
    const int64_t ch = i % channels;
    const int64_t src = voxel(patch, sub, side) * channels + ch;
    const float scaled = expand(mode[src]) * scale;
    if constexpr (correction) {
        const float estimate = expand(prediction[patch * 4 * channels + 4 * ch + sub]);
        output[src] = truncate((scaled - timestep * estimate) / scale);
    } else {
        output[i] = truncate(scaled);
    }
}

__device__ float sum_block(float value, float* partial) {
    const unsigned lane = threadIdx.x;
    partial[lane] = value;
    __syncthreads();
    for (unsigned half = threads / 2; half; half /= 2) {
        if (lane < half) partial[lane] += partial[lane + half];
        __syncthreads();
    }
    const float result = partial[0];
    __syncthreads();
    return result;
}

__global__ void ada_norm_kernel(const Bf16* x, const Bf16* modulation, Bf16* output,
                                int64_t width, int64_t index) {
    __shared__ float partial[threads];
    const int64_t base = static_cast<int64_t>(blockIdx.x) * width;
    float sum = 0;
    for (int64_t col = threadIdx.x; col < width; col += threads)
        sum += expand(x[base + col]);
    const float mean = sum_block(sum, partial) / width;
    float squares = 0;
    for (int64_t col = threadIdx.x; col < width; col += threads) {
        const float delta = expand(x[base + col]) - mean;
        squares += delta * delta;
    }
    const float rstd = 1.0f / sqrtf(sum_block(squares, partial) / width + 1e-5f);
    for (int64_t col = threadIdx.x; col < width; col += threads) {
        const float norm = (expand(x[base + col]) - mean) * rstd;
        const float scale = 1.0f + expand(modulation[(index + 1) * width + col]);
        output[base + col] = truncate(norm * scale + expand(modulation[index * width + col]));
    }
}

__global__ void residual_kernel(const Bf16* update, const Bf16* modulation, const float* bias,
                                Bf16* x, int64_t elements, int64_t width, int64_t index) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const int64_t col = i % width;
    const float value = expand(x[i]) + expand(modulation[index * width + col]) * expand(update[i]);
    const auto rounded = truncate(value);
    x[i] = bias ? truncate(expand(rounded) + bias[col]) : rounded;
}

__global__ void qk_kernel(Bf16* q, Bf16* k, const Bf16* qw, const Bf16* kw,
                           int64_t heads, int64_t side) {
    __shared__ float partial[threads], normalised[threads];
    constexpr int64_t width = 128;
    const unsigned col = threadIdx.x;
    const int64_t row = blockIdx.x / heads;
    const int64_t offset = static_cast<int64_t>(blockIdx.x) * width;
    Bf16* vector = (blockIdx.y ? k : q) + offset;
    const Bf16* gain = blockIdx.y ? kw : qw;
    const float value = expand(vector[col]);
    const float rstd = 1.0f / sqrtf(sum_block(value * value, partial) / width + 0x1p-23f);
    normalised[col] = expand(truncate(value * rstd * expand(gain[col])));
    __syncthreads();
    const unsigned pair = col & ~1U;
    float angle = 0;
    if (pair >= 32) {
        const bool across = pair >= 80;
        const int axis = across ? 80 : 32;
        const int64_t coordinate = across ? row % side : row / side;
        angle = coordinate * expf(-logf(10000.0f) * ((pair - axis) / 2) / 24);
    }
    float sine, cosine;
    sincosf(angle, &sine, &cosine);
    vector[col] = col & 1 ? truncate(sine * normalised[pair] + cosine * normalised[pair + 1])
                         : truncate(cosine * normalised[pair] - sine * normalised[pair + 1]);
}

int device_result() {
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

dim3 grid(int64_t elements) {
    return dim3(static_cast<unsigned>((elements + threads - 1) / threads));
}

template<bool correction>
int layout(const RadArgs* a, RadStream stream) {
    const auto c = rad_args_geti_or(a, "c", 0);
    const auto side = rad_args_geti_or(a, "side", 0);
    const auto* prediction = correction ? static_cast<const Bf16*>(a->t[1].data) : nullptr;
    const auto rows = a->t[1].shape[0];
    const auto elements = rows * 4 * c;
    hipLaunchKernelGGL((layout_kernel<correction>), grid(elements), dim3(threads), 0,
                       (hipStream_t)stream, static_cast<const Bf16*>(a->t[0].data), prediction,
                       static_cast<Bf16*>(a->t[correction ? 2 : 1].data), elements, c, side,
                       static_cast<float>(rad_args_getf_or(a, "scale", 1.0)),
                       static_cast<float>(rad_args_getf_or(a, "t", 0.0)));
    return device_result();
}
} // namespace

extern "C" int imagesr_hip_pack(const RadArgs* a, RadStream stream) {
    return layout<false>(a, stream);
}

extern "C" int imagesr_hip_correct(const RadArgs* a, RadStream stream) {
    return layout<true>(a, stream);
}

extern "C" int imagesr_hip_ada_norm(const RadArgs* a, RadStream stream) {
    const auto width = rad_args_geti_or(a, "n", 0);
    const auto index = rad_args_geti_or(a, "index", 0);
    hipLaunchKernelGGL(ada_norm_kernel, dim3(static_cast<unsigned>(a->t[0].shape[0])), dim3(threads), 0,
                       (hipStream_t)stream, static_cast<const Bf16*>(a->t[0].data),
                       static_cast<const Bf16*>(a->t[1].data),
                       static_cast<Bf16*>(a->t[2].data), width, index);
    return device_result();
}

extern "C" int imagesr_hip_residual(const RadArgs* a, RadStream stream) {
    const auto width = rad_args_geti_or(a, "n", 0);
    const auto index = rad_args_geti_or(a, "index", 0);
    const auto elements = a->t[0].shape[0] * width;
    hipLaunchKernelGGL(residual_kernel, grid(elements), dim3(threads), 0, (hipStream_t)stream,
                       static_cast<const Bf16*>(a->t[0].data), static_cast<const Bf16*>(a->t[1].data),
                       static_cast<const float*>(a->t[2].data), static_cast<Bf16*>(a->t[3].data),
                       elements, width, index);
    return device_result();
}

extern "C" int imagesr_hip_qk(const RadArgs* a, RadStream stream) {
    const auto heads = rad_args_geti_or(a, "heads", 0);
    const auto side = rad_args_geti_or(a, "side", 0);
    hipLaunchKernelGGL(qk_kernel, dim3(static_cast<unsigned>(a->t[0].shape[0] * heads), 2),
                       dim3(threads), 0, (hipStream_t)stream, static_cast<Bf16*>(a->t[0].data),
                       static_cast<Bf16*>(a->t[1].data), static_cast<const Bf16*>(a->t[2].data),
                       static_cast<const Bf16*>(a->t[3].data), heads, side);
    return device_result();
}
