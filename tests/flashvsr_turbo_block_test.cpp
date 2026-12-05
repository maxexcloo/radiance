#include "rad_test.h"
#include "plugin_loader.h"
#include "../core/gen/flashvsr_turbo_block.h"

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
    TurboTransformerBlock block(8, width, TurboLayer::sliding);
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

RAD_TEST_MAIN()
