#pragma once

#include "../format/safetensors.h"
#include "flashvsr_turbo_block.h"
#include "flashvsr_turbo_condition.h"

#include <cstring>

namespace flashvsr {

// Executes a prefix of the 30 Turbo blocks. Each layer owns its stream KV;
// only the current layer's checkpoint parameters are converted to BF16.
class TurboBlockStack {
public:
    TurboBlockStack(int height, int width, int layers) {
        if (layers < 1 || layers > 30) throw std::invalid_argument("invalid FlashVSR+ stack depth");
        blocks_.reserve(layers);
        for (int i = 0; i < layers; ++i) blocks_.emplace_back(height, width, i);
    }

    std::vector<uint16_t> chunk(const TurboHostKernels& ops, const rad::SafeTensorsFile& checkpoint,
                                std::vector<uint16_t> residual, const TurboCondition& condition) {
        // A missing later tensor or failed kernel must leave every layer at the same offset.
        auto next = blocks_;
        for (std::size_t i = 0; i < next.size(); ++i) {
            const auto prefix = "blocks." + std::to_string(i) + ".";
            std::vector<std::vector<uint16_t>> storage;
            auto tensor = [&](const std::string& key, std::initializer_list<int64_t> shape) -> TurboBF16 {
                const auto* t = checkpoint.find(prefix + key);
                if (!t || t->dtype != RAD_F32 || !std::ranges::equal(t->shape, shape))
                    throw std::invalid_argument("invalid FlashVSR+ checkpoint tensor " + prefix + key);
                auto& values = storage.emplace_back(t->numel());
                for (std::size_t j = 0; j < values.size(); ++j) {
                    float v;
                    std::memcpy(&v, t->data + j * sizeof(v), sizeof(v));
                    values[j] = rad_f32_to_bf16(v);
                }
                return values;
            };
            auto linear = [&](const std::string& key, int out, int in) {
                return TurboProjection{tensor(key + ".weight", {out, in}), tensor(key + ".bias", {out})};
            };
            constexpr int d = turbo_width;
            auto attention = [&](const std::string& key) {
                return TurboAttentionWeights{linear(key + ".q", d, d), linear(key + ".k", d, d),
                    linear(key + ".v", d, d), linear(key + ".o", d, d),
                    tensor(key + ".norm_q.weight", {d}), tensor(key + ".norm_k.weight", {d})};
            };
            const TurboBlockWeights weights{attention("self_attn"), attention("cross_attn"),
                linear("ffn.0", turbo_ffn_width, d), linear("ffn.2", d, turbo_ffn_width),
                tensor("norm3.weight", {d}), tensor("norm3.bias", {d}), tensor("modulation", {1, 6, d})};
            residual = next[i].chunk(ops, weights, residual, condition.modulation, condition.text);
        }
        blocks_.swap(next);
        return residual;
    }

private:
    std::vector<TurboTransformerBlock> blocks_;
};

} // namespace flashvsr
