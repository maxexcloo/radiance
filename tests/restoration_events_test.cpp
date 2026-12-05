// SPDX-License-Identifier: Apache-2.0
#include "server_fakes.h"
#include "cpp-httplib/httplib.h"
#include "gen/restoration_driver.h"
#include "mm/imaging.h"
#include "rad_device.h"
#include "rad_plugin.h"
#include "server/front.h"

TEST(upscale_status_stream_follows_the_driver_and_survives_owner_detach) {
    if (!mm::decoder_available()) SKIP("image codec unavailable");
    struct Stream {
        RadStream value = nullptr;
        ~Stream() { if (value) rad_stream_destroy(value); }
    } device;
    REQUIRE_EQ(rad_stream_create(&device.value, 0), RAD_OK);
    Program program;
    program.restoration = {16, 4, 1};
    gen::RestorationDriver driver;
    REQUIRE_EQ(driver.init(program, 0, device.value), RAD_OK);
    struct Bridge final : IRestorationGen {
        gen::RestorationDriver& drv;
        explicit Bridge(gen::RestorationDriver& d) : drv(d) {}
        const RadRestorationDecl& info() const override { return drv.info(); }
        int submit(gen::RestorationRequest r, std::string* why) override { return drv.submit(std::move(r), why); }
        int submit(gen::ClipRestorationRequest r, std::string* why) override { return drv.submit(std::move(r), why); }
        int64_t queued() const override { return drv.queued(); }
    } bridge(driver);
    TransportOptions options;
    options.host = "127.0.0.1";
    options.port = 0;
    options.api_key = "test-key";
    Front front(options, 0);
    Fixture fixture(Fixture::Tweak{[&](ServerOptions&, Deps& d) {
        d.restoration = &bridge;
        d.front = &front;
    }});
    front.attach("test-model", {}, fixture.srv.get());
    std::thread listener([&] { front.run(); });
    struct Stop {
        Front& front;
        std::thread& listener;
        ~Stop() { front.stop(); listener.join(); }
    } stop{front, listener};
    for (int i = 0; !front.port() && i < 200; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    REQUIRE(front.port() > 0);
    httplib::Client client("127.0.0.1", front.port());
    client.set_read_timeout(5, 0);
    std::vector<uint8_t> pixels(12 * 7 * 3, 64), png;
    std::string why;
    REQUIRE_EQ(mm::encode_image(pixels.data(), 12, 7, 3, "png", 0, &png, &why), RAD_OK);
    HttpRequest create;
    create.method = "POST";
    create.path = "/v1/upscales";
    create.form = {{"model", "", "", "test-model"}, {"scale", "", "", "2"},
                   {"source", "a.png", "image/png", std::string(png.begin(), png.end())}};
    HttpRequest stretched = create;
    stretched.form[1] = {"size", "", "", "24x7"};
    const auto refused = fixture.srv->router().dispatch(stretched);
    CHECK_EQ(refused.status, 400);
    CHECK_EQ(json::parse(refused.body)["error"]["param"], "size");
    auto event = [](HttpResponse& stream) {
        const std::string prefix = "event: upscale.updated\ndata: ";
        for (int i = 0; i < 5; ++i) {
            std::string chunk;
            const bool more = stream.next(chunk);
            if (chunk.starts_with(prefix))
                return std::pair{more, json::parse(chunk.substr(prefix.size()))};
            if (!more) break;
        }
        return std::pair{false, json::object()};
    };
    for (const std::string state : {"cancelled", "completed", "failed"}) {
        create.headers["Idempotency-Key"] = state;
        const auto created = fixture.srv->router().dispatch(create);
        REQUIRE_EQ(created.status, 202);
        const std::string path = "/v1/upscales/" + json::parse(created.body)["id"].get<std::string>();
        const auto retry = fixture.srv->router().dispatch(create);
        REQUIRE_EQ(retry.status, 202);
        CHECK_EQ(json::parse(retry.body)["id"], json::parse(created.body)["id"]);
        HttpRequest get;
        get.path = path;
        get.query["stream"] = "true";
        auto stream = fixture.srv->router().dispatch(get);
        REQUIRE(stream.streaming());
        CHECK_EQ(event(stream).second["status"], "queued");
        if (state == "cancelled") {
            const auto denied = client.Get(path + "?stream=true");
            REQUIRE(denied);
            CHECK_EQ(denied->status, 401);
            client.set_bearer_token_auth(options.api_key);
            std::string wire;
            client.Get(path + "?stream=true", [&](const char* bytes, size_t n) {
                wire.append(bytes, n);
                return wire.find("\n\n") == std::string::npos;
            });
            CHECK(has(wire, "event: upscale.updated"));
            for (int i = 0; i < 250 && front.activity("test-model").leases > 1; ++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            CHECK_EQ(front.activity("test-model").leases, 1);
            const auto status = client.Get(path);
            REQUIRE(status);
            CHECK_EQ(json::parse(status->body)["status"], "queued");
        }
        for (int i = 0; !driver.queued() && i < 200; ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        REQUIRE(driver.next(0));
        CHECK_EQ(event(stream).second["status"], "in_progress");
        if (state == "cancelled") {
            get.method = "DELETE";
            CHECK_EQ(fixture.srv->router().dispatch(get).status, 202);
            CHECK_EQ(event(stream).second["status"], "cancelling");
            CHECK_EQ(driver.done(), RAD_OK);
        } else if (state == "failed") {
            driver.shutdown("test backend failure", RAD_E_DEVICE);
        } else {
            for (int pass = 0; pass < 6; ++pass) {
                if (pass) REQUIRE(driver.next(pass));
                if (pass % 3 == 2) {
                    const auto& output = driver.readbacks().front();
                    std::fill_n(static_cast<uint16_t*>(output.host), output.bytes / 2, 0);
                }
                REQUIRE_EQ(driver.done(), RAD_OK);
                if (pass == 2) CHECK_EQ(event(stream).second["progress"], 50);
            }
        }
        auto last = event(stream);
        if (last.first) last = event(stream);  /* Last tile before the encoded result. */
        CHECK(!last.first);
        CHECK_EQ(last.second["status"], state);
        if (state == "failed") CHECK_EQ(last.second["error"], "test backend failure");
        if (state == "completed") {
            REQUIRE(front.detach("test-model", 5000));
            const auto kept = client.Get(path + "?stream=true");
            REQUIRE(kept);
            CHECK_EQ(kept->get_header_value("Content-Type"), "text/event-stream");
            CHECK(has(kept->body, "\"status\":\"completed\""));
            const auto content = client.Get(path + "/content");
            REQUIRE(content);
            CHECK_EQ(content->get_header_value("Content-Type"), "image/png");
            REQUIRE(client.Delete(path));
            const auto missing = client.Get(path + "?stream=true");
            REQUIRE(missing);
            CHECK_EQ(missing->status, 404);
            front.attach("test-model", {}, fixture.srv.get());
        }
    }
}
RAD_TEST_MAIN()
