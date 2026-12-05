#include "rad_test.h"
#include "plugin_loader.h"
#include "flashvsr_turbo_trace.h"
#include "../core/gen/flashvsr_turbo_stack.h"

#include <fstream>

using namespace flashvsr;

TEST(checkpoint_blocks_accumulate_both_text_residuals) {
    // Full F32 shapes backed by sparse file holes. Only cross_attn.o.bias[0]
    // is nonzero, making the output the input plus both learned biases.
    const auto path = radtest::tmp_path("two.safetensors");
    std::string header = "{";
    uint64_t offset = 0;
    std::array<uint64_t, 2> bias_offsets{};
    for (int i = 0; i < 2; ++i) {
        auto tensor = [&](const std::string& name, std::initializer_list<int> shape) {
            uint64_t bytes = sizeof(float);
            std::string dims;
            for (auto d : shape) {
                bytes *= d;
                if (!dims.empty()) dims += ",";
                dims += std::to_string(d);
            }
            if (name == "cross_attn.o.bias") bias_offsets[i] = offset;
            if (offset) header += ",";
            header += "\"blocks." + std::to_string(i) + "." + name + "\":{\"dtype\":\"F32\",\"shape\":[" +
                      dims + "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + bytes) + "]}";
            offset += bytes;
        };
        auto projection = [&](const std::string& name, int in, int out) {
            tensor(name + ".weight", {out, in});
            tensor(name + ".bias", {out});
        };
        for (const std::string attention : {"cross_attn.", "self_attn."}) {
            for (const auto* key : {"q", "k", "v", "o"}) projection(attention + key, 1536, 1536);
            tensor(attention + "norm_q.weight", {1536});
            tensor(attention + "norm_k.weight", {1536});
        }
        projection("ffn.0", 1536, 8960);
        projection("ffn.2", 8960, 1536);
        tensor("norm3.weight", {1536});
        tensor("norm3.bias", {1536});
        tensor("modulation", {1, 6, 1536});
    }
    header += "}";
    header.resize((header.size() + 7) / 8 * 8, ' ');
    const uint64_t length = header.size(), data_start = sizeof(length) + length;
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&length), sizeof(length));
        out.write(header.data(), length);
        out.seekp(data_start + offset - 1).put(0);
        for (int i = 0; i < 2; ++i) {
            const float bias = i == 0 ? 2.f : 8.f;
            out.seekp(data_start + bias_offsets[i]).write(reinterpret_cast<const char*>(&bias), sizeof(bias));
        }
        REQUIRE(out.good());
    }
    rad::SafeTensorsFile checkpoint;
    REQUIRE_EQ(checkpoint.open(path), RAD_OK);
    KernelPlugin plugin;
    plugin.open_named_or_throw("libref", false);
    const TurboHostKernels ops{plugin.row_or_throw("ref_gemm_nt_bias")->launch,
        plugin.row_or_throw("ref_rmsnorm_p")->launch, plugin.row_or_throw("ref_ln_mod")->launch,
        plugin.row_or_throw("ref_gate_add")->launch, plugin.row_or_throw("ref_layernorm")->launch,
        plugin.row_or_throw("ref_attn_cross")->launch};
    TurboBlockStack stack(8, 8, 2);
    TurboCondition condition;
    condition.modulation.resize(6 * turbo_width);
    condition.text.resize(turbo_width);
    std::vector<uint16_t> input(4 * 8 * 8 * turbo_width, rad_f32_to_bf16(1.f));
    int observed = 0;
    auto output = stack.chunk(ops, checkpoint, std::move(input), condition, [&](int layer, TurboBF16 values) {
        CHECK_EQ(layer, observed++);
        CHECK_EQ(rad_bf16_to_f32(values.front()), layer == 0 ? 3.f : 11.f);
    });
    CHECK_EQ(observed, 2);
    TurboBlockStack second(8, 8, 1, 1);
    std::vector<uint16_t> resumed(4 * 8 * 8 * turbo_width, rad_f32_to_bf16(1.f));
    auto isolated = second.chunk(ops, checkpoint, std::move(resumed), condition,
        [](int layer, TurboBF16) { CHECK_EQ(layer, 1); });
    CHECK_EQ(rad_bf16_to_f32(isolated.front()), 9.f);
    REQUIRE_EQ(output.size(), 4u * 8 * 8 * turbo_width);
    for (std::size_t i = 0; i < output.size(); ++i)
        REQUIRE_EQ(rad_bf16_to_f32(output[i]), i % turbo_width == 0 ? 11.f : 1.f);
}

TEST(prefix_comparison_stops_on_permuted_values) {
    const std::filesystem::path path(radtest::tmp_path("conditioned.bf16"));
    std::array<uint16_t, 2> values{rad_f32_to_bf16(1.f), rad_f32_to_bf16(2.f)};
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(values.data()), sizeof(values));
    compare_turbo_boundary(path.parent_path(), "conditioned", values, 0);
    std::swap(values[0], values[1]);
    bool stopped = false;
    try { compare_turbo_boundary(path.parent_path(), "conditioned", values, .01); }
    catch (const std::runtime_error& error) { stopped = std::string(error.what()) == "relative L2 limit exceeded at conditioned"; }
    CHECK(stopped);
}

RAD_TEST_MAIN()
