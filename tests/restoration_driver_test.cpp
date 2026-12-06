// SPDX-License-Identifier: Apache-2.0
#include "gen/restoration_driver.h"
#include "rad_device.h"
#include "rad_plugin.h"
#include "rad_test.h"

#include <algorithm>
#include <array>

using namespace rad::gen;

struct Stream {
    RadStream value = nullptr;
    ~Stream() { if (value) rad_stream_destroy(value); }
};

TEST(restoration_executes_each_pass_and_rounds_after_stitching) {
    rad::Program program;
    program.restoration = {16, 4, 1};
    Stream stream;
    REQUIRE_EQ(rad_stream_create(&stream.value, 0), RAD_OK);
    int changes = 0;
    RestorationDriver driver;
    driver.on_queue_change([&] { ++changes; });
    REQUIRE_EQ(driver.init(program, 0, stream.value), RAD_OK);
    auto ticket = std::make_shared<RestorationTicket>();
    std::string why;
    REQUIRE_EQ(driver.submit({12, 7, 2, std::vector<uint8_t>(12 * 7 * 3, 64), ticket}, &why), RAD_OK);
    CHECK_EQ(driver.queued(), 1);
    for (int tile = 0; tile < 2; ++tile) {
        const std::array passes{RAD_GEN_PASS_COND, RAD_GEN_PASS_DENOISE, RAD_GEN_PASS_DECODE};
        for (const int pass : passes) {
            const RadBatch* batch = driver.next(tile);
            REQUIRE(batch);
            CHECK_EQ(batch->gen, pass);
            CHECK_EQ(batch->plugin_words_h[0], 2);
            if (pass == RAD_GEN_PASS_COND) {
                REQUIRE_EQ(rad_stream_sync(stream.value), RAD_OK);
                const auto* pixels = static_cast<const uint16_t*>(batch->gen_b->px);
                CHECK_EQ(pixels[0], rad_f32_to_bf16(2.0f * 64 / 255 - 1));
            }
            if (pass == RAD_GEN_PASS_DECODE) {
                REQUIRE_EQ(driver.readbacks().size(), 1u);
                const auto& output = driver.readbacks().front();
                auto* pixels = static_cast<uint16_t*>(output.host);
                std::fill_n(pixels, output.bytes / sizeof(uint16_t), rad_f32_to_bf16(tile ? 1.0f : -1.0f));
            }
            REQUIRE_EQ(driver.done(), RAD_OK);
        }
    }
    Image result;
    REQUIRE(ticket->next(&result, 0, nullptr));
    CHECK_EQ(result.w, 24);
    CHECK_EQ(result.h, 14);
    CHECK_EQ(result.px.front(), 0);
    CHECK_EQ(result.px[12 * 3], 128);
    CHECK_EQ(result.px.back(), 255);
    CHECK_EQ(ticket->status(), RAD_OK);
    CHECK_EQ(driver.running(), 0);
    CHECK_EQ(changes, 2);
}

TEST(restoration_cancellation_releases_the_request_at_a_pass_boundary) {
    rad::Program program;
    program.restoration = {16, 4, 1};
    Stream stream;
    REQUIRE_EQ(rad_stream_create(&stream.value, 0), RAD_OK);
    RestorationDriver driver;
    REQUIRE_EQ(driver.init(program, 0, stream.value), RAD_OK);
    auto ticket = std::make_shared<RestorationTicket>();
    std::string why;
    REQUIRE_EQ(driver.submit({1, 1, 1, {0, 0, 0}, ticket}, &why), RAD_OK);
    REQUIRE(driver.next(0));
    ticket->cancel.store(true);
    REQUIRE_EQ(driver.done(), RAD_OK);
    CHECK_EQ(ticket->status(), RAD_E_CANCELLED);
    CHECK_EQ(driver.running(), 0);
    CHECK(driver.next(1) == nullptr);
}

RAD_TEST_MAIN()
