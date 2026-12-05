#include "rad_test.h"
#include "plugin_loader.h"
#include "../core/gen/flashvsr_turbo_lq.h"

using namespace flashvsr;

TEST(first_lq_stage_matches_warmup_continuation_and_reset) {
    KernelPlugin plugin;
    plugin.open_named_or_throw("libref", false);
    const auto gemm = plugin.row_or_throw("ref_gemm_nt_bias")->launch;
    const auto norm = plugin.row_or_throw("ref_l2norm_chan")->launch;
    constexpr int out = TurboLQConv1::channels, taps = TurboLQConv1::taps;
    std::vector<uint16_t> weight(out * taps), bias(out), gain(out);
    for (int d = 0; d < out; ++d) {
        for (int j = 0; j < 3; ++j) {
            const int channel = (d * 31 + j * 53) % 768;
            const int tap = (((channel * 4 + (d + j) % 4) * 3 + (d + 2 * j) % 3) * 3 + (d / 3 + j) % 3);
            weight[d * taps + tap] = rad_f32_to_bf16((d % 7 - 2 + j) * .25f);
        }
        bias[d] = rad_f32_to_bf16((d % 9 - 4) * .0625f);
        gain[d] = rad_f32_to_bf16((d % 11 + 3) * .125f);
    }
    constexpr int h = 32, w = 48, bytes = h * w * 3;
    std::vector<uint8_t> rgb(9 * bytes);
    for (int t = 0; t < 9; ++t)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                for (int c = 0; c < 3; ++c)
                    rgb[t * bytes + (y * w + x) * 3 + c] = uint8_t(t * 31 + y * 13 + x * 7 + c * 53 + t * (x % 17));

    // Pinned stream_forward through the first SiLU with synthetic checkpoint-layout weights.
    constexpr int sample[] = {0, 4181, 12484, 23071};
    constexpr float expected[][4] = {
        {.1201171875, -.1630859375, .10009765625, -.0179443359375},
        {.12353515625, -.06640625, -.15234375, .419921875},
        {-.0478515625, .455078125, -.09130859375, .2734375},
        {-.107421875, .361328125, -.09130859375, .2734375}
    };
    auto push = [&](TurboLQConv1& stream, int first, int count) {
        return stream.chunk(gemm, norm, {weight, bias}, gain, std::span(rgb).subspan(first * bytes, count * bytes));
    };
    auto check = [&](const auto& result, int fixture) {
        REQUIRE_EQ(result.size(), 2u * (h / 16) * (w / 16) * out);
        for (int i = 0; i < 4; ++i)
            CHECK_EQ(rad_bf16_to_f32(result[sample[i]]), expected[fixture][i]);
    };
    TurboLQConv1 stream(h, w);
    check(push(stream, 0, 1), 0);
    check(push(stream, 1, 4), 1);
    check(push(stream, 5, 4), 2);
    TurboLQConv1 reset(h, w);
    push(reset, 5, 1);
    check(push(reset, 5, 4), 3);
}

RAD_TEST_MAIN()
