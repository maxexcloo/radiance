#include "rad_test.h"
#include "plugin_loader.h"
#include "../core/gen/flashvsr_turbo_lq.h"
#include "../core/gen/flashvsr_turbo_decoder.h"

#include <cstdlib>
#include <memory>

using namespace flashvsr;

TEST(lq_projection_matches_warmup_continuation_and_reset) {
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
    std::vector<uint8_t> rgb(33 * bytes);
    for (int t = 0; t < 33; ++t)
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

    // Leave untouched pages of the synthetic 432 MiB conv2 matrix demand-zero.
    constexpr int n2 = TurboLQProjection::channels, taps2 = TurboLQProjection::taps;
    std::unique_ptr<uint16_t, decltype(&std::free)> storage(
        static_cast<uint16_t*>(std::calloc(n2 * taps2, sizeof(uint16_t))), &std::free);
    REQUIRE(storage != nullptr);
    std::span<uint16_t> weight2(storage.get(), n2 * taps2);
    std::vector<uint16_t> bias2(n2), gain2(n2), linear(1536 * n2), linear_bias(1536);
    for (int d = 0; d < n2; ++d) {
        for (int j = 0; j < 2; ++j) {
            const int c = (d * 17 + j * 77) % out;
            const int tap = (((c * 4 + (d + j * 2) % 4) * 3 + (d / 3 + j) % 3) * 3 + (d + j) % 3);
            weight2[d * taps2 + tap] = rad_f32_to_bf16((d % 7 - 3 + j) * .125f);
        }
        bias2[d] = rad_f32_to_bf16((d % 7 - 3) * .0625f);
        gain2[d] = rad_f32_to_bf16((d % 13 + 3) * .125f);
    }
    for (int d = 0; d < 1536; ++d) {
        linear[d * n2 + (d * 13 + 3) % n2] = rad_f32_to_bf16((d % 5 + 1) * .25f);
        linear_bias[d] = rad_f32_to_bf16((d % 9 - 4) * .0625f);
    }
    const TurboLQWeights all{{weight, bias}, {weight2, bias2}, {linear, linear_bias}, gain, gain2};
    auto project = [&](TurboLQProjection& state, int first, int count) {
        return state.chunk(gemm, norm, all, std::span(rgb).subspan(first * bytes, count * bytes));
    };
    constexpr int token_sample[] = {0, 1794, 4275, 9150};
    constexpr float token_expected[][4] = {
        {-.25390625, .5546875, -.0634765625, -.08935546875},
        {-.234375, .6328125, .052734375, -.07666015625},
        {-.2578125, .796875, -.00390625, -.0849609375}
    };
    auto check_tokens = [&](const auto& tokens, int fixture) {
        REQUIRE_EQ(tokens.size(), (h / 16) * (w / 16) * 1536u);
        for (int i = 0; i < 4; ++i)
            CHECK_EQ(rad_bf16_to_f32(tokens[token_sample[i]]), token_expected[fixture][i]);
    };
    TurboLQProjection full(h, w), fresh(h, w);
    REQUIRE(project(full, 0, 1).empty());
    check_tokens(project(full, 1, 4), 0);
    check_tokens(project(full, 5, 4), 1);
    REQUIRE(project(fresh, 5, 1).empty());
    check_tokens(project(fresh, 5, 4), 2);

    // The runner consumes frame 0 once and four condition grids per denoiser chunk.
    std::vector<uint16_t> patch(1536 * 64), noise(16 * 4 * 4 * 6);
    for (int d = 0; d < 1536; ++d)
        patch[d * 64 + (d * 7 + 3) % 64] = rad_f32_to_bf16((d % 5 + 1) * .25f);
    constexpr int sites[] = {0, 1553, 13397, 18556, 29948, 36863};
    constexpr float joined[][6] = {
        {-.50390625, -.62890625, .02783203125, 2.65625, .296875, .201171875},
        {-.41796875, -.388671875, .462890625, 3.40625, .62890625, .28515625}
    };
    TurboLQProjection conditioned(h, w);
    for (int chunk = 0; chunk < 2; ++chunk) {
        for (int i = 0; i < int(noise.size()); ++i)
            noise[i] = rad_f32_to_bf16(((i * 13 + chunk * 5) % 61 - 30) * .0625f);
        const auto clip = chunk == 0 ? std::span(rgb).first(17 * bytes) : std::span(rgb).subspan(17 * bytes);
        int observed = 0;
        const auto entry = conditioned.block0_input(gemm, norm, all, {patch, linear_bias}, noise, clip,
            [&](int t, TurboBF16 grid) {
                CHECK_EQ(t, observed++);
                if (chunk == 0 && t < 2) check_tokens(grid, t);
            });
        CHECK_EQ(observed, 4);
        REQUIRE_EQ(entry.size(), 4u * 6 * 1536);
        for (int i = 0; i < 6; ++i)
            CHECK_EQ(rad_bf16_to_f32(entry[sites[i]]), joined[chunk][i]);
    }
}

TEST(decoder_stem_matches_first_and_later_condition_groups) {
    KernelPlugin plugin;
    plugin.open_named_or_throw("libref", false);
    const auto conv = plugin.row_or_throw("ref_conv2d_nhwc")->launch;
    constexpr int frames = 2, h = 2, w = 3;
    std::vector<uint16_t> initial(512 * 784 * 9), bias(512), deepen(512 * 512 * 9), latents(16 * frames * h * w);
    for (int d = 0; d < 512; ++d) {
        initial[((d * 784 + (d * 37) % 784) * 3 + d % 3) * 3 + (d / 3) % 3] = rad_f32_to_bf16(1.f);
        bias[d] = rad_f32_to_bf16(d % 9 * .125f);
        deepen[(d * 512 + (d * 13) % 512) * 9 + 4] = rad_f32_to_bf16(1.f);
    }
    for (int i = 0; i < int(latents.size()); ++i) latents[i] = rad_f32_to_bf16((i % 47 - 23) * .375f);
    const TurboDecoderStemWeights weights{{initial, bias}, deepen};
    constexpr int sites[] = {0, 549, 1208, 1633, 2288, 3132, 3614, 4466, 5384, 6020};
    constexpr float expected[][10] = {
        {0, 1.453125, .96875, 0, 0, .56640625, .375, .01953125, 0, .71484375},
        {0, 1.453125, 0, .08984375, .71484375, 1.2890625, .375, .75, 0, 1.4140625}
    };
    for (int step = 0; step < 2; ++step) {
        const int count = 4 * frames - (step == 0 ? 3 : 0);
        std::vector<uint8_t> rgb(count * 8 * h * 8 * w * 3);
        for (int t = 0; t < count; ++t)
            for (int y = 0; y < 8 * h; ++y)
                for (int x = 0; x < 8 * w; ++x)
                    for (int c = 0; c < 3; ++c)
                        rgb[((t * 8 * h + y) * 8 * w + x) * 3 + c] = uint8_t(t * 31 + y * 11 + x * 7 + c * 59);
        const auto stem = turbo_decoder_stem(conv, weights, frames, h, w, step == 0, latents, rgb);
        REQUIRE_EQ(stem.size(), frames * h * w * 512u);
        for (int j = 0; j < 10; ++j) CHECK_EQ(rad_bf16_to_f32(stem[sites[j]]), expected[step][j]);
    }
}

TEST(first_decoder_memblocks_keep_each_layers_last_input_frame) {
    KernelPlugin plugin;
    plugin.open_named_or_throw("libref", false);
    const auto conv = plugin.row_or_throw("ref_conv2d_nhwc")->launch;
    // For channel zero each block computes current + previous input.
    std::vector<uint16_t> pair(512 * 1024 * 9), identity(512 * 512 * 9), bias(512);
    pair[512 * 9 + 4] = identity[4] = rad_f32_to_bf16(1.f);
    TurboMemWeights block{{{pair, bias}, {identity, bias}, {identity, bias}}};
    const TurboDecoderGroupWeights weights{block, block, block};
    auto input = [](int start) {
        std::vector<uint16_t> frames(2 * 512);
        frames[0] = rad_f32_to_bf16(float(start));
        frames[512] = rad_f32_to_bf16(float(start + 1));
        return frames;
    };
    TurboDecoderGroup<512> stream(1, 1), fresh(1, 1);
    auto first = stream.chunk(conv, weights, 2, input(1));
    CHECK_EQ(rad_bf16_to_f32(first[0]), 1.f);
    CHECK_EQ(rad_bf16_to_f32(first[512]), 5.f);
    auto damaged = weights;
    damaged[2][0].weight = {};
    bool rejected = false;
    try { stream.chunk(conv, damaged, 2, input(3)); }
    catch (const std::invalid_argument&) { rejected = true; }
    REQUIRE(rejected);
    auto continued = stream.chunk(conv, weights, 2, input(3));
    auto reset = fresh.chunk(conv, weights, 2, input(3));
    CHECK_EQ(rad_bf16_to_f32(continued[0]), 12.f);
    CHECK_EQ(rad_bf16_to_f32(continued[512]), 20.f);
    CHECK_EQ(rad_bf16_to_f32(reset[0]), 3.f);
    CHECK_EQ(rad_bf16_to_f32(reset[512]), 13.f);

    // The centre tap negates the nearest-neighbour output, as decoder.10 preserves signed features.
    std::vector<uint16_t> grow(512 * 512), project(256 * 512 * 9), features(512 * 2);
    grow[0] = rad_f32_to_bf16(1.f);
    project[4] = rad_f32_to_bf16(-1.f);
    features[0] = rad_f32_to_bf16(2.f);
    features[512] = rad_f32_to_bf16(7.f);
    const auto enlarged = turbo_decoder_resize<512>(conv, grow, project, 1, 2, 1, features);
    REQUIRE_EQ(enlarged.size(), 2u * 4 * 256);
    for (int p = 0; p < 8; ++p)
        CHECK_EQ(rad_bf16_to_f32(enlarged[p * 256]), p % 4 < 2 ? -2.f : -7.f);
}

TEST(decoder_tgrow_splits_channel_halves_into_consecutive_frames) {
    KernelPlugin plugin;
    plugin.open_named_or_throw("libref", false);
    const auto conv = plugin.row_or_throw("ref_conv2d_nhwc")->launch;
    constexpr int channels = 256;
    std::vector<uint16_t> grow(2 * channels * channels), project(128 * channels * 9), features(4 * channels);
    grow[0] = rad_f32_to_bf16(1.f);
    grow[channels * channels] = rad_f32_to_bf16(-1.f);
    project[4] = rad_f32_to_bf16(1.f);
    for (int i = 0; i < 4; ++i) features[i * channels] = rad_f32_to_bf16(float(i + 1));
    const auto out = turbo_decoder_resize<256>(conv, grow, project, 1, 2, 2, features);
    REQUIRE_EQ(out.size(), 4u * 2 * 4 * 128);
    for (int t = 0; t < 4; ++t)
        for (int p = 0; p < 8; ++p) {
            const float sample = float((t / 2) * 2 + (p % 4) / 2 + 1);
            CHECK_EQ(rad_bf16_to_f32(out[(t * 8 + p) * 128]), t % 2 ? -sample : sample);
        }
}

RAD_TEST_MAIN()
