#include "rad_test.h"
#include "plugin_loader.h"
#include "../core/gen/flashvsr_turbo_block.h"
#include "../core/gen/flashvsr_turbo_condition.h"
#include "../core/gen/flashvsr_turbo_output.h"

using namespace flashvsr;

TEST(first_sliding_block_matches_two_upstream_chunks) {
    KernelPlugin plugin;
    plugin.open_named_or_throw("libref", false);
    const TurboHostKernels ops{plugin.row_or_throw("ref_gemm_nt_bias")->launch,
        plugin.row_or_throw("ref_rmsnorm_p")->launch, plugin.row_or_throw("ref_ln_mod")->launch,
        plugin.row_or_throw("ref_gate_add")->launch, plugin.row_or_throw("ref_layernorm")->launch,
        plugin.row_or_throw("ref_attn_cross")->launch};
    constexpr int dim = turbo_width, width = 8, rows = 4 * 8 * width;
    std::vector<uint16_t> matrices[4], biases[4];
    TurboProjection p[4];
    for (int l = 0; l < 4; ++l) {
        matrices[l].resize(dim * dim);
        biases[l].resize(dim);
        for (int d = 0; d < dim; ++d) {
            matrices[l][d * dim + (d * 5 + 17 * l + 3) % dim] = rad_f32_to_bf16((d % 5 + 1) * .25f);
            biases[l][d] = rad_f32_to_bf16((d % 7 - l) * .03125f);
        }
        p[l] = {matrices[l], biases[l]};
    }
    std::vector<uint16_t> nq(dim), nk(dim), norm_bias(dim), mod(6 * dim), time(6 * dim), context(7 * dim);
    for (int d = 0; d < dim; ++d) {
        nq[d] = rad_f32_to_bf16((d % 13 + 4) * .125f);
        norm_bias[d] = rad_f32_to_bf16((d % 7 - 3) * .0625f);
        nk[d] = rad_f32_to_bf16((d % 7 + 4) * .125f);
    }
    for (int i = 0; i < 6 * dim; ++i) {
        mod[i] = rad_f32_to_bf16((i % 17 - 8) * .03125f);
        time[i] = rad_f32_to_bf16((i % 19 - 9) * .03125f + (i / dim == 2 ? .875f : 0.f));
    }
    std::vector<uint16_t> ff_w[2], ff_b[2];
    TurboProjection ffn[2];
    for (int l = 0; l < 2; ++l) {
        const int n = l == 0 ? turbo_ffn_width : dim, k = l == 0 ? dim : turbo_ffn_width;
        ff_w[l].resize(n * k);
        ff_b[l].resize(n);
        for (int d = 0; d < n; ++d) {
            ff_w[l][d * k + (d * 11 + 3) % k] = rad_f32_to_bf16((d % 5 + 1) * .125f);
            ff_b[l][d] = rad_f32_to_bf16((d % 5 - 2) * .0625f);
        }
        ffn[l] = {ff_w[l], ff_b[l]};
    }
    const TurboAttentionWeights att{p[0], p[1], p[2], p[3], nq, nk};
    const TurboAttentionWeights cross{p[2], p[0], p[3], p[1], nk, nq};
    const TurboBlockWeights weights{att, cross, ffn[0], ffn[1], nq, norm_bias, mod};
    TurboTransformerBlock block(8, width, 1);
    std::vector<uint16_t> x(rows * dim);
    // Synthetic checkpoint-layout weights, pinned forward_stream and CPU math SDPA.
    constexpr int sample_rows[] = {0, 1, 9, 117, 193, 255};
    constexpr int channels[] = {0, 193, 452, 898, 1129, 1535};
    constexpr float expected[][6] = {
        {-2.203125, .99609375, -2.1875, -.78125, 2.0, -.7421875},
        {1.1015625, .6171875, .0732421875, 1.15625, .34765625, -.55859375}
    };
    for (int chunk = 0; chunk < 2; ++chunk) {
        for (int r = 0; r < rows; ++r) {
            const int row = r + chunk * rows;
            for (int d = 0; d < dim; ++d)
                x[r * dim + d] = rad_f32_to_bf16(((row * 37 + d * 19 + row % 23 * (d % 31)) % 257 - 128) * .015625f);
        }
        for (int j = 0; j < 7; ++j)
            for (int d = 0; d < dim; ++d)
                context[j * dim + d] = rad_f32_to_bf16(((d * 13 + j * 29 + (j + chunk + 1) * (d % 37)) % 127 - 63) * .03125f);
        for (int i = 5 * dim; i < 6 * dim; ++i)
            time[i] = rad_f32_to_bf16((i % 19 - 9) * .03125f + .5f + chunk * .25f);
        const auto output = block.chunk(ops, weights, x, time, context);
        for (int i = 0; i < 6; ++i)
            CHECK_EQ(rad_bf16_to_f32(output[sample_rows[i] * dim + channels[i]]), expected[chunk][i]);
    }
}

TEST(turbo_prepares_one_step_time_and_text_for_all_blocks) {
    KernelPlugin plugin;
    plugin.open_named_or_throw("libref", false);
    std::array<std::vector<uint16_t>, 4> matrices, biases;
    auto projection = [&](int slot, int in, int out) -> TurboProjection {
        auto& matrix = matrices[slot];
        auto& bias = biases[slot];
        matrix.resize(in * out);
        bias.resize(out);
        for (int d = 0; d < out; ++d) {
            matrix[d * in + (7 * d + 3) % in] = rad_f32_to_bf16((d % 5 + 1) * .25f);
            bias[d] = rad_f32_to_bf16((d % 9 - 4) * .0625f);
        }
        return {matrix, bias};
    };
    const auto hidden = projection(0, 1536, 1536);
    TurboConditionWeights weights{projection(1, 256, 1536), hidden, projection(2, 1536, 9216),
                                  projection(3, 4096, 1536), hidden};
    std::vector<uint16_t> context(2 * 4096);
    for (int i = 0; i < int(context.size()); ++i)
        context[i] = rad_f32_to_bf16((i % 43 - 21) * .0625f);
    const auto prepared = turbo_condition(plugin.row_or_throw("ref_gemm_nt_bias")->launch,
                                          plugin.row_or_throw("ref_silu")->launch, weights, context);
    // Pinned sinusoidal_embedding_1d and Torch BF16 linear/activation fixture.
    auto check = [](TurboBF16 values, std::array<float, 6> expected) {
        const std::array<std::size_t, 6> sites{0, 17, 211, 899, values.size() - 2, values.size() - 1};
        for (int i = 0; i < 6; ++i) CHECK_EQ(rad_bf16_to_f32(values[sites[i]]), expected[i]);
    };
    check(prepared.time_embedding, {-.2890625, .25, .0693359375, .5703125, .1748046875, .10546875});
    check(prepared.modulation, {-.0673828125, .404296875, .015625, .796875, .1953125, .2314453125});
    check(prepared.text, {-.232421875, .84375, 0, 1.1796875, -.13671875, .020263671875});
}

TEST(output_head_unpatches_and_updates_the_noisy_latents) {
    KernelPlugin plugin;
    plugin.open_named_or_throw("libref", false);
    constexpr int h = 3, w = 7, rows = 4 * h * w, dim = 1536;
    std::vector<uint16_t> x(rows * dim), noise(rows * 64), time(dim), mod(2 * dim), weight(64 * dim), bias(64);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < dim; ++c)
            x[r * dim + c] = rad_f32_to_bf16(((r * 13 + c * 3 + r * (c % 11)) % 79 - 39) * .0625f);
    for (int i = 0; i < rows * 64; ++i) noise[i] = rad_f32_to_bf16((i % 23 - 11) * .125f);
    for (int i = 0; i < dim; ++i) time[i] = rad_f32_to_bf16((i % 13 - 6) * .125f);
    for (int i = 0; i < 2 * dim; ++i) mod[i] = rad_f32_to_bf16((i % 17 - 8) * .0625f);
    for (int i = 0; i < 64; ++i) {
        weight[i * dim + i * 17 % dim] = rad_f32_to_bf16((i % 7 + 1) * .25f);
        bias[i] = rad_f32_to_bf16((i % 5 - 2) * .125f);
    }
    auto result = turbo_velocity(plugin.row_or_throw("ref_ln_mod")->launch,
                                 plugin.row_or_throw("ref_gemm_nt_bias")->launch,
                                 {{weight, bias}, mod}, time, x, h, w);
    REQUIRE_EQ(result.size(), noise.size());
    // Pinned OutputHead, FlashVSRDiT.unpatchify and FlowMatchInferenceScheduler.step.
    constexpr int sites[] = {0, 1, 14, 83, 336, 592, 2893, 4492, 5375};
    constexpr float velocity[] = {-.6171875, -.625, 1.234375, 2.578125, -.333984375, -.734375, .640625, -2.125, -.0078125};
    constexpr float denoised[] = {-.7578125, -.625, -.859375, -2.203125, .7109375, 1.484375, .234375, 1.625, .6328125};
    for (int i = 0; i < 9; ++i) CHECK_EQ(rad_bf16_to_f32(result[sites[i]]), velocity[i]);
    turbo_latent_step(noise, result);
    for (int i = 0; i < 9; ++i) CHECK_EQ(rad_bf16_to_f32(result[sites[i]]), denoised[i]);
}

RAD_TEST_MAIN()
