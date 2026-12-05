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

struct TurboAttentionWeights {
    TurboProjection q, k, v, o;
    TurboBF16 norm_q, norm_k;
};

inline constexpr int turbo_ffn_width = 8960;

// BF16 execution views of blocks.1, with modulation rows in checkpoint order.
struct TurboBlockWeights {
    TurboAttentionWeights self, cross;
    TurboProjection ffn_up, ffn_down;
    TurboBF16 norm3_weight, norm3_bias, modulation;
};

struct TurboHostKernels {
    RadLaunchFn gemm_nt_bias, rmsnorm_p, ln_mod, gate_add, layernorm, attn_cross;
};

// One stream. Context contains valid, already text-embedded tokens in row order.
class TurboSlidingBlock {
public:
    TurboSlidingBlock(int height, int width) : height_(height), width_(width) {
        if (height <= 0 || width <= 0 || height % 8 || width % 8 ||
            int64_t(height) * width > INT32_MAX / 4)
            throw std::invalid_argument("invalid FlashVSR+ token grid");
        for (int h = 0; h < turbo_heads; ++h) streams_.emplace_back(height / 8, width / 8);
    }

    std::vector<uint16_t> chunk(const TurboHostKernels& ops, const TurboBlockWeights& w,
                                TurboBF16 x, TurboBF16 time, TurboBF16 context) {
        const int rows = 4 * height_ * width_;
        const auto size = std::size_t(rows) * turbo_width;
        if (x.size() != size || time.size() != 6 * turbo_width || w.modulation.size() != time.size() ||
            w.norm3_weight.size() != turbo_width || w.norm3_bias.size() != turbo_width ||
            context.empty() || context.size() % turbo_width || context.size() / turbo_width > INT32_MAX)
            throw std::invalid_argument("invalid FlashVSR+ activation or modulation dimensions");
        std::vector<uint16_t> mod(time.size()), input(size), q(size), k(size), v(size);
        for (std::size_t i = 0; i < time.size(); ++i)
            mod[i] = rad_f32_to_bf16(rad_bf16_to_f32(time[i]) + rad_bf16_to_f32(w.modulation[i]));

        int32_t bounds[] = {0, rows};
        RadTensor cu{bounds, RAD_I32, 1, {2}, {1}};
        const auto mod_rows = TurboBF16(mod);
        const std::initializer_list<RadParam> norm_params = {RAD_INT("M", rows), RAD_INT("n", turbo_width),
                                                             RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16")};
        auto modulate = [&](TurboBF16 state, int group) {
            const auto shift = mod_rows.subspan(group * turbo_width, turbo_width);
            const auto scale = mod_rows.subspan((group + 1) * turbo_width, turbo_width);
            launch(ops.ln_mod, {matrix(state, rows), matrix(scale, 1), cu, matrix(input, rows)}, norm_params);
            for (std::size_t i = 0; i < size; ++i)
                input[i] = rad_f32_to_bf16(rad_bf16_to_f32(input[i]) + rad_bf16_to_f32(shift[i % turbo_width]));
        };
        auto gated_add = [&](TurboBF16 delta, int gate, std::vector<uint16_t>& state) {
            launch(ops.gate_add, {matrix(delta, rows), matrix(mod_rows.subspan(gate * turbo_width, turbo_width), 1),
                                  cu, matrix(state, rows)},
                   {RAD_INT("M", rows), RAD_INT("n", turbo_width), RAD_STR("dtype", "bf16"), RAD_STR("act", "none")});
        };
        modulate(x, 0);
        project(ops, w.self.q, input, q, rows);
        project(ops, w.self.k, input, k, rows);
        project(ops, w.self.v, input, v, rows);
        normalise(ops, q, w.self.norm_q, input, rows);
        normalise(ops, k, w.self.norm_k, input, rows);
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
        project(ops, w.self.o, input, q, rows);
        std::copy(x.begin(), x.end(), input.begin());
        gated_add(q, 2, input);

        const int text_rows = int(context.size() / turbo_width);
        int32_t text_bounds[] = {0, text_rows};
        const RadTensor text_cu{text_bounds, RAD_I32, 1, {2}, {1}};
        std::vector<uint16_t> attended(size);
        launch(ops.layernorm, {matrix(input, rows), channel_vector(w.norm3_weight),
                               channel_vector(w.norm3_bias), matrix(attended, rows)}, norm_params);
        project(ops, w.cross.q, attended, q, rows);
        normalise(ops, q, w.cross.norm_q, attended, rows);
        k.resize(context.size());
        v.resize(context.size());
        project(ops, w.cross.k, context, k, text_rows);
        normalise(ops, k, w.cross.norm_k, v, text_rows);
        project(ops, w.cross.v, context, v, text_rows);
        launch(ops.attn_cross, {matrix(q, rows), matrix(k, text_rows), matrix(v, text_rows),
                                cu, text_cu, matrix(attended, rows)},
               {RAD_INT("M", rows), RAD_INT("head_dim", turbo_head_dim), RAD_INT("gqa", 1),
                RAD_INT("causal", 0), RAD_STR("dtype", "bf16")});
        project(ops, w.cross.o, attended, q, rows, "none", input);

        modulate(q, 3);
        constexpr int slab = 64;
        std::vector<uint16_t> expanded(slab * turbo_ffn_width);
        for (int start = 0; start < rows; start += slab) {
            const int count = std::min(slab, rows - start);
            auto tokens = std::span(input).subspan(std::size_t(start) * turbo_width, count * turbo_width);
            auto hidden = std::span(expanded).first(count * turbo_ffn_width);
            project(ops, w.ffn_up, tokens, hidden, count, "gelu_tanh");
            project(ops, w.ffn_down, hidden, tokens, count);
        }
        gated_add(input, 5, q);
        streams_.swap(next);
        offset_ += 4;
        return q;
    }

private:
    static RadTensor matrix(TurboBF16 data, int rows) {
        const auto cols = int64_t(data.size() / rows);
        return {const_cast<uint16_t*>(data.data()), RAD_BF16, 2, {rows, cols}, {cols, 1}};
    }

    static RadTensor channel_vector(TurboBF16 data) {
        return {const_cast<uint16_t*>(data.data()), RAD_BF16, 1, {int64_t(data.size())}, {1}};
    }

    static void project(const TurboHostKernels& ops, const TurboProjection& p,
                        TurboBF16 source, std::span<uint16_t> out, int rows,
                        const char* act = "none", TurboBF16 residual = {}) {
        const auto in_dim = source.size() / rows, out_dim = out.size() / rows;
        if (p.weight.size() != in_dim * out_dim || p.bias.size() != out_dim)
            throw std::invalid_argument("invalid FlashVSR+ projection dimensions");
        launch(ops.gemm_nt_bias, {matrix(source, rows), matrix(p.weight, int(out_dim)), channel_vector(p.bias),
                                  residual.empty() ? RadTensor{} : matrix(residual, rows), matrix(out, rows)},
               {RAD_INT("M", rows), RAD_INT("N", out_dim), RAD_INT("K", in_dim),
                RAD_STR("dtype", "bf16"), RAD_STR("act", act)});
    }

    static void normalise(const TurboHostKernels& ops, std::span<uint16_t> projected, TurboBF16 gain,
                          std::span<uint16_t> scratch, int rows) {
        if (gain.size() != turbo_width) throw std::invalid_argument("invalid FlashVSR+ Q/K gain");
        launch(ops.rmsnorm_p, {matrix(projected, rows), matrix(scratch, rows)},
               {RAD_INT("M", rows), RAD_INT("n", turbo_width), RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16")});
        for (std::size_t i = 0; i < projected.size(); ++i)
            projected[i] = rad_f32_to_bf16(rad_bf16_to_f32(scratch[i]) * rad_bf16_to_f32(gain[i % turbo_width]));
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
