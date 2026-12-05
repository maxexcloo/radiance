#pragma once

#include "flashvsr_turbo_attention.h"
#include "rad_wan_dit.h"

namespace flashvsr {

inline constexpr int turbo_heads = 12;
inline constexpr int turbo_width = turbo_heads * turbo_head_dim;
using TurboBF16 = std::span<const uint16_t>;

struct TurboProjection {
    TurboBF16 weight, bias; // Contiguous [out, in] and [out].
};

// BF16 execution views of blocks.1.self_attn.* and the first three rows of
// blocks.1.modulation (shift_msa, scale_msa, gate_msa).
struct TurboBlockWeights {
    TurboProjection q, k, v, o;
    TurboBF16 norm_q, norm_k, modulation;
};

struct TurboHostKernels {
    RadLaunchFn gemm_nt_bias, rmsnorm_p, ln_mod, gate_add;
};

// One stream, from the residual entering block 1 up to its cross-attention.
class TurboSlidingBlock {
public:
    TurboSlidingBlock(int height, int width) : height_(height), width_(width) {
        if (height <= 0 || width <= 0 || height % 8 || width % 8 ||
            int64_t(height) * width > INT32_MAX / 4)
            throw std::invalid_argument("invalid FlashVSR+ token grid");
        for (int h = 0; h < turbo_heads; ++h) streams_.emplace_back(height / 8, width / 8);
    }

    std::vector<uint16_t> chunk(const TurboHostKernels& ops, const TurboBlockWeights& w,
                                TurboBF16 x, TurboBF16 time) {
        const int rows = 4 * height_ * width_;
        const auto size = std::size_t(rows) * turbo_width;
        if (x.size() != size || time.size() != 3 * turbo_width || w.modulation.size() != time.size() ||
            w.norm_q.size() != turbo_width || w.norm_k.size() != turbo_width)
            throw std::invalid_argument("invalid FlashVSR+ activation or modulation dimensions");
        std::vector<uint16_t> mod(time.size()), input(size), q(size), k(size), v(size);
        for (std::size_t i = 0; i < time.size(); ++i)
            mod[i] = rad_f32_to_bf16(rad_bf16_to_f32(time[i]) + rad_bf16_to_f32(w.modulation[i]));

        int32_t bounds[] = {0, rows};
        RadTensor cu{bounds, RAD_I32, 1, {2}, {1}};
        const auto mod_rows = TurboBF16(mod);
        const std::initializer_list<RadParam> norm_params = {RAD_INT("M", rows), RAD_INT("n", turbo_width),
                                                             RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16")};
        launch(ops.ln_mod, {matrix(x, rows), matrix(mod_rows.subspan(turbo_width, turbo_width), 1),
                            cu, matrix(input, rows)}, norm_params);
        for (std::size_t i = 0; i < size; ++i)
            input[i] = rad_f32_to_bf16(rad_bf16_to_f32(input[i]) + rad_bf16_to_f32(mod[i % turbo_width]));

        auto project = [&](const TurboProjection& p, TurboBF16 source, std::vector<uint16_t>& out) {
            if (p.weight.size() != turbo_width * turbo_width || p.bias.size() != turbo_width)
                throw std::invalid_argument("invalid FlashVSR+ projection dimensions");
            RadTensor bias{const_cast<uint16_t*>(p.bias.data()), RAD_BF16, 1, {turbo_width}, {1}};
            launch(ops.gemm_nt_bias, {matrix(source, rows), matrix(p.weight, turbo_width), bias, {},
                                      matrix(out, rows)},
                   {RAD_INT("M", rows), RAD_INT("N", turbo_width), RAD_INT("K", turbo_width),
                    RAD_STR("dtype", "bf16")});
        };
        project(w.q, input, q);
        project(w.k, input, k);
        project(w.v, input, v);
        auto normalise = [&](std::vector<uint16_t>& projected, TurboBF16 gain) {
            launch(ops.rmsnorm_p, {matrix(projected, rows), matrix(input, rows)}, norm_params);
            for (std::size_t i = 0; i < size; ++i)
                projected[i] = rad_f32_to_bf16(rad_bf16_to_f32(input[i]) * rad_bf16_to_f32(gain[i % turbo_width]));
        };
        normalise(q, w.norm_q);
        normalise(k, w.norm_k);
        rotate(q, k, rows);

        // Keep the previous chunk intact if a later head or output kernel fails.
        auto next = streams_;
        const auto windows = rows / turbo_window_tokens;
        std::vector<TurboWindow> qw(windows), kw(windows), vw(windows);
        for (int head = 0; head < turbo_heads; ++head) {
            for (int row = 0; row < rows; ++row) {
                const auto [win, slot] = window_slot(row);
                const auto i = std::size_t(row) * turbo_width + head * turbo_head_dim;
                std::copy_n(q.data() + i, turbo_head_dim, qw[win].data() + slot);
                std::copy_n(k.data() + i, turbo_head_dim, kw[win].data() + slot);
                std::copy_n(v.data() + i, turbo_head_dim, vw[win].data() + slot);
            }
            const auto attention = turbo_sliding_attention(next[head], qw, kw, vw);
            for (int row = 0; row < rows; ++row) {
                const auto [win, slot] = window_slot(row);
                const auto i = std::size_t(row) * turbo_width + head * turbo_head_dim;
                std::copy_n(attention.output[win].data() + slot, turbo_head_dim, input.data() + i);
            }
        }
        project(w.o, input, q);
        std::copy(x.begin(), x.end(), input.begin());
        launch(ops.gate_add, {matrix(q, rows), matrix(mod_rows.last(turbo_width), 1), cu, matrix(input, rows)},
               {RAD_INT("M", rows), RAD_INT("n", turbo_width), RAD_STR("dtype", "bf16"), RAD_STR("act", "none")});
        streams_.swap(next);
        offset_ += 4;
        return input;
    }

private:
    static RadTensor matrix(TurboBF16 data, int rows) {
        return {const_cast<uint16_t*>(data.data()), RAD_BF16, 2, {rows, turbo_width}, {turbo_width, 1}};
    }

    static void launch(RadLaunchFn op, std::initializer_list<RadTensor> operands,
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

    std::pair<int, int> window_slot(int row) const {
        const int t = row / (height_ * width_), y = row / width_ % height_, x = row % width_;
        const int window = (t / 2 * (height_ / 8) + y / 8) * (width_ / 8) + x / 8;
        const int slot = ((t % 2 * 8 + y % 8) * 8 + x % 8) * turbo_head_dim;
        return {window, slot};
    }

    void rotate(std::vector<uint16_t>& q, std::vector<uint16_t>& k, int rows) const {
        using namespace rad_wan_dit;
        static_assert(turbo_head_dim == head_width);
        std::array<float, pairs> inv;
        for (int pair = 0; pair < pairs; ++pair) {
            const int axis = pair_axis(pair);
            inv[pair] = std::pow(10000.f, -float(pair_in_axis(pair, axis)) /
                                           (axis == 0 ? time_pairs : spatial_pairs));
        }
        for (int row = 0; row < rows; ++row) {
            for (int pair = 0; pair < pairs; ++pair) {
                const int axis = pair_axis(pair);
                const auto pos = coordinate(row, axis, height_, width_) + (axis == 0 ? offset_ : 0);
                // FlashVSR builds angles in FP32 and rotates adjacent pairs in FP64.
                const double angle = float(pos) * inv[pair], c = std::cos(angle), s = std::sin(angle);
                for (auto* tensor : {q.data(), k.data()}) {
                    for (int h = 0; h < turbo_heads; ++h) {
                        auto* z = tensor + std::size_t(row) * turbo_width + h * head_width + 2 * pair;
                        const double re = rad_bf16_to_f32(z[0]), im = rad_bf16_to_f32(z[1]);
                        z[0] = rad_f32_to_bf16(float(re * c - im * s));
                        z[1] = rad_f32_to_bf16(float(im * c + re * s));
                    }
                }
            }
        }
    }

    int height_, width_;
    int64_t offset_ = 0;
    std::vector<TurboSlidingKV> streams_;
};

} // namespace flashvsr
