#pragma once

#include "../format/safetensors.h"
#include "flashvsr_turbo_block.h"
#include "flashvsr_turbo_condition.h"

#include <cstring>
#include <functional>

namespace flashvsr {

// Own the BF16 execution views for a single checkpoint component or block.
class TurboSafeWeights {
public:
    explicit TurboSafeWeights(const rad::SafeTensorsFile& file, std::string prefix = {})
        : file_(file), prefix_(std::move(prefix)) {}

    TurboBF16 tensor(const std::string& key, std::initializer_list<int64_t> shape) {
        const auto* t = file_.find(prefix_ + key);
        if (!t || t->dtype != RAD_F32 || !std::ranges::equal(t->shape, shape))
            throw std::invalid_argument("invalid FlashVSR+ checkpoint tensor " + prefix_ + key);
        auto& values = storage_.emplace_back(t->numel());
        for (std::size_t j = 0; j < values.size(); ++j) {
            float v;
            std::memcpy(&v, t->data + j * sizeof(v), sizeof(v));
            values[j] = rad_f32_to_bf16(v);
        }
        return values;
    }

    TurboProjection linear(const std::string& key, int out, int in) {
        return {tensor(key + ".weight", {out, in}), tensor(key + ".bias", {out})};
    }

private:
    const rad::SafeTensorsFile& file_;
    std::string prefix_;
    std::vector<std::vector<uint16_t>> storage_;
};

// Executes consecutive layers of the 30-block Turbo stack. Each layer owns its stream KV;
// only the current layer's checkpoint parameters are converted to BF16.
class TurboBlockStack {
public:
    TurboBlockStack(int height, int width, int layers, int first_layer = 0) : first_layer_(first_layer) {
        if (first_layer < 0 || first_layer >= 30 || layers < 1 || layers > 30 - first_layer) throw std::invalid_argument("invalid FlashVSR+ stack depth");
        blocks_.reserve(layers);
        for (int i = 0; i < layers; ++i) blocks_.emplace_back(height, width, first_layer + i);
    }

    std::vector<uint16_t> chunk(const TurboHostKernels& ops, const rad::SafeTensorsFile& checkpoint,
                                std::vector<uint16_t> residual, const TurboCondition& condition,
                                const std::function<void(int, TurboBF16)>& observe_block = {}) {
        // A missing later tensor or failed kernel must leave every layer at the same offset.
        auto next = blocks_;
        for (std::size_t i = 0; i < next.size(); ++i) {
            const int layer = first_layer_ + int(i);
            TurboSafeWeights source(checkpoint, "blocks." + std::to_string(layer) + ".");
            constexpr int d = turbo_width;
            auto attention = [&](const std::string& key) {
                return TurboAttentionWeights{source.linear(key + ".q", d, d), source.linear(key + ".k", d, d),
                    source.linear(key + ".v", d, d), source.linear(key + ".o", d, d),
                    source.tensor(key + ".norm_q.weight", {d}), source.tensor(key + ".norm_k.weight", {d})};
            };
            const TurboBlockWeights weights{attention("self_attn"), attention("cross_attn"),
                source.linear("ffn.0", turbo_ffn_width, d), source.linear("ffn.2", d, turbo_ffn_width),
                source.tensor("norm3.weight", {d}), source.tensor("norm3.bias", {d}), source.tensor("modulation", {1, 6, d})};
            residual = next[i].chunk(ops, weights, residual, condition.modulation, condition.text);
            if (observe_block) observe_block(layer, residual);
        }
        blocks_.swap(next);
        return residual;
    }

private:
    int first_layer_;
    std::vector<TurboTransformerBlock> blocks_;
};

} // namespace flashvsr
