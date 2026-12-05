#include "rad_test.h"
#include "../core/gen/flashvsr_turbo_attention.h"

// FlashVSR_Plus b515ffc6 build_stream_sparse_layout and CPU math SDPA over
// its dense expanded token mask. Output repeats by token and channel parity.
static void check_attention(flashvsr::TurboLayer layer, const unsigned masks[][6], const float expected[][6][4]) {
    flashvsr::TurboWindowKV stream(1, 3, layer);
    std::vector<flashvsr::TurboWindow> q(6), k(6), v(6);
    for (int chunk = 0; chunk < 3; ++chunk) {
        for (int w = 0; w < 6; ++w) {
            const int b = chunk * 6 + w;
            for (int t = 0; t < 128; ++t) {
                const int i = t * 128, p = t % 2;
                // Equal draft queries on chunk 1 force strict-threshold ties.
                q[w][i] = rad_f32_to_bf16(chunk == 1 ? 0 : b * 3 % 11 - 5 + 6 * p);
                q[w][i + 1] = rad_f32_to_bf16(chunk == 1 ? 0 : b * 7 % 9 - 4 - 3 * p);
                k[w][i] = rad_f32_to_bf16(b * 5 % 13 - 6 - 4 * p);
                k[w][i + 1] = rad_f32_to_bf16(b * 3 % 7 - 3 + 2 * p);
                for (int d = 0; d < 128; ++d)
                    v[w][i + d] = rad_f32_to_bf16((b * 11 % 17 - 8) * .25f +
                        (d % 2) * (b % 3 - 1) * .5f + p * .375f);
            }
        }
        const auto result = flashvsr::turbo_window_attention(stream, q, k, v);
        for (int w = 0; w < 6; ++w) {
            unsigned mask = 0;
            for (auto block : result.selected[w]) {
                REQUIRE(block < 15);
                mask |= 1u << block;
            }
            REQUIRE_EQ(mask, masks[chunk][w]);
            for (int t = 0; t < 128; ++t)
                for (int d = 0; d < 128; ++d)
                    REQUIRE_EQ(rad_bf16_to_f32(result.output[w][t * 128 + d]),
                               expected[chunk][w][2 * (t % 2) + d % 2]);
        }
    }
}

TEST(sliding_attention_matches_upstream_masks_and_dense_bf16_output) {
    constexpr unsigned masks[3][6] = {
        {11, 62, 52, 18, 43, 54}, {1, 1, 2, 1, 1, 2}, {74, 106, 2, 217, 362, 290}
    };
    constexpr float expected[3][6][4] = {
        {{-.98046875, -1.46875, -.64453125, -1.0703125},
         {.96484375, .94140625, -.58203125, -.1689453125},
         {-.30078125, .056640625, -.921875, -.43359375},
         {.65625, .65625, .5703125, .5703125},
         {-.73046875, -1.1953125, -.75, -.50390625},
         {.265625, .486328125, -.671875, -.228515625}},
        {{2.1875, 1.6875, 2.1875, 1.6875}, {2.1875, 1.6875, 2.1875, 1.6875},
         {.6875, .6875, .6875, .6875}, {2.1875, 1.6875, 2.1875, 1.6875},
         {2.1875, 1.6875, 2.1875, 1.6875}, {.6875, .6875, .6875, .6875}},
        {{1.1015625, .7265625, .59765625, .349609375},
         {.1640625, .0693359375, .328125, .173828125},
         {.1240234375, .1240234375, .0125732421875, .0125732421875},
         {.1767578125, .1171875, 1.078125, .6484375},
         {-.255859375, -.19921875, .2099609375, .08154296875},
         {-.8359375, -.5859375, -.154296875, -.11181640625}}
    };
    check_attention(flashvsr::TurboLayer::sliding, masks, expected);
}

TEST(original_attention_matches_upstream_masks_and_dense_bf16_output) {
    constexpr unsigned masks[3][6] = {
        {11, 62, 52, 36, 43, 54}, {1, 1, 1, 1, 1, 1}, {2708, 148, 4228, 9248, 4244, 148}
    };
    constexpr float expected[3][6][4] = {
        {{-0.98046875, -1.46875, -0.64453125, -1.0703125},
         {0.96484375, 0.94140625, -0.58203125, -0.1689453125},
         {-0.30078125, 0.056640625, -0.921875, -0.43359375},
         {-0.875, -0.376953125, -0.98828125, -0.48828125},
         {-0.73046875, -1.1953125, -0.75, -0.50390625},
         {0.265625, 0.486328125, -0.671875, -0.228515625}},
        {{-1.8125, -2.3125, -1.8125, -2.3125},
         {-1.8125, -2.3125, -1.8125, -2.3125},
         {-1.8125, -2.3125, -1.8125, -2.3125},
         {-1.8125, -2.3125, -1.8125, -2.3125},
         {-1.8125, -2.3125, -1.8125, -2.3125},
         {-1.8125, -2.3125, -1.8125, -2.3125}},
        {{-0.2353515625, -0.0947265625, -0.29296875, -0.1064453125},
         {-0.16796875, 0.01708984375, -0.578125, -0.263671875},
         {0.1240234375, 0.1240234375, -0.46875, -0.2275390625},
         {-0.263671875, -0.134765625, -0.59765625, -0.412109375},
         {0.333984375, 0.3125, -0.287109375, -0.10595703125},
         {-0.24609375, -0.03857421875, -0.625, -0.29296875}}
    };
    check_attention(flashvsr::TurboLayer::original, masks, expected);
}

RAD_TEST_MAIN()
