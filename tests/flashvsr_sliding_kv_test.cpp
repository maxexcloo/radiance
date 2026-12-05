#include "rad_test.h"
#include "../core/gen/flashvsr_turbo_sliding_kv.h"

// Dense chronological oracle for the stream candidate relation and suffix
// gather in OpenImagingLab/FlashVSR_Plus b515ffc6, attention_backends/sparse.py.
TEST(turbo_candidates_and_kv_match_dense_history_across_chunks) {
    constexpr int rows = 3, cols = 4, grid = rows * cols;
    flashvsr::TurboSlidingKV stream(rows, cols);
    std::vector<flashvsr::TurboWindow> keys(2 * grid), values(2 * grid);
    auto sample = [](int block, std::size_t i) {
        return static_cast<std::uint16_t>(349 * block + 17 * i);
    };
    for (int chunk = 0; chunk < 4; ++chunk) {
        const int start = chunk * 2 * grid;
        for (int k = 0; k < 2 * grid; ++k) {
            for (std::size_t i = 0; i < keys[k].size(); ++i) {
                keys[k][i] = sample(start + k, i);
                values[k][i] = ~keys[k][i];
            }
        }
        const int first = std::max(0, start - grid);
        const int end = start + 2 * grid;
        std::vector<unsigned> visits(2 * grid * (end - first));
        auto verify = [&](std::size_t q, std::size_t k, const auto& key, const auto& value) {
            REQUIRE(q < 2 * grid);
            REQUIRE(k < static_cast<std::size_t>(end - first));
            ++visits[q * (end - first) + k];
            for (auto i : {0u, 127u, 8192u, 16383u}) {
                const auto expected = sample(first + k, i);
                CHECK_EQ(key[i], expected);
                CHECK_EQ(value[i], static_cast<std::uint16_t>(~expected));
            }
        };
        stream.chunk(keys, values, [&](std::size_t count, auto candidates) {
            REQUIRE_EQ(count, static_cast<std::size_t>(end - first));
            candidates(verify);
        });
        for (int q = 0; q < 2 * grid; ++q) {
            for (int k = first; k < end; ++k) {
                const bool near = std::abs(q % grid / cols - k % grid / cols) <= 1 &&
                                  std::abs(q % cols - k % cols) <= 1;
                CHECK_EQ(visits[q * (end - first) + k - first], unsigned(near));
            }
        }
    }
}

RAD_TEST_MAIN()
