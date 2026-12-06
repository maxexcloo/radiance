/* The guarded fleet status stream, with host drivers and the native scheduler. */
#include "rad_test.h"
#include "engine_priv.h"
#include "server/adapters.h"
#include "server/server.h"
#define SCHED_FAKES_KV_ONLY
#include "sched_fakes.h"
#include "gen/restoration_driver.h"
#include "gen/shape_driver.h"
#include "../core/fleet/fleet.cpp"
#include "cpp-httplib/httplib.h"

namespace rad::fleet {
namespace {

struct ShapeQueue final : server::IShapeGen {
    gen::ShapeDriver driver;
    const gen::ShapeGenInfo& info() const override { return driver.info(); }
    int submit(std::unique_ptr<gen::ShapeRequest> r, std::string* why) override {
        return driver.submit(std::move(r), why);
    }
    int64_t queued() const override { return driver.queued(); }
    int64_t running() const override { return driver.running(); }
};

struct FleetActivityTestAccess {
    static void run() {
        FleetConfig config;
        REQUIRE_EQ(parse("models:\n  video:\n    model: /m/video.rad\n", "activity.yaml", &config),
                   RAD_OK);
        config.models.front().cfg.host = "127.0.0.1";
        config.models.front().cfg.port = 0;
        Fleet fleet(config);
        auto& front = fleet.front_;
        front.add("video", {}, 5000, false);
        fleet.add_routes();
        std::thread listener([&] { front.run(); });
        struct Stop {
            server::Front& front;
            std::thread& listener;
            ~Stop() { front.stop(); listener.join(); }
        } stop{front, listener};
        for (int i = 0; !front.port() && i < 200; ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        REQUIRE(front.port() > 0);
        httplib::Client client("127.0.0.1", front.port());
        client.set_read_timeout(5, 0);
        const char* path = "/admin/fleet?stream=true";
        const auto denied = client.Get(path, httplib::Headers{{"Origin", "https://other.example"}});
        REQUIRE(denied);
        CHECK_EQ(denied->status, 403);

        auto read_rows = [&](auto consume) {
            std::string buffer;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            client.Get(path, [&](const char* data, size_t n) {
                buffer.append(data, n);
                size_t end;
                while ((end = buffer.find("\n\n")) != std::string::npos) {
                    const auto event = buffer.substr(0, end);
                    buffer.erase(0, end + 2);
                    if (event.starts_with(":")) continue;
                    const std::string prefix = "event: fleet.updated\ndata: ";
                    if (!event.starts_with(prefix)) return false;
                    auto payload = json::parse(event.substr(prefix.size()));
                    if (!consume(payload["models"][0])) return false;
                }
                return std::chrono::steady_clock::now() < deadline;
            });
        };
        std::vector<json> rows;
        std::thread waiter;
        int waiting_status = 0;
        read_rows([&](const json& row) {
            rows.push_back(row);
            if (rows.size() == 1) front.loading("video");
            else if (rows.size() == 2) {
                waiter = std::thread([&] {
                    server::HttpRequest q;
                    q.method = "POST";
                    q.path = "/v1/completions";
                    q.body = R"({"model":"video","prompt":"hello","max_tokens":1})";
                    waiting_status = front.forward(std::move(q)).status;
                });
            } else if (rows.size() == 3) front.fail("video", "load failed", 5000);
            else if (rows.back()["state"] == "failed" && rows.back()["front_waiting"] == 0) {
                front.retry("video");
                front.set_parked("video", true);
            } else if (rows.back()["state"] == "parked") return false;
            return true;
        });
        if (waiter.joinable()) waiter.join();
        REQUIRE(rows.size() >= 4);
        CHECK_EQ(rows[0]["state"], "cold");
        CHECK_EQ(rows[1]["state"], "loading");
        CHECK_EQ(rows[2]["front_waiting"], 1);
        CHECK_EQ(rows.back()["front_waiting"], 0);
        CHECK_EQ(rows.back()["state"], "parked");
        CHECK_EQ(waiting_status, 503);

        const auto snapshot = client.Get("/admin/fleet");
        REQUIRE(snapshot);
        CHECK_EQ(json::parse(snapshot->body)["models"][0]["state"], "parked");
        CHECK(!json::parse(snapshot->body)["models"][0].contains("engine_queued"));
        CHECK_EQ(front.activity("video").leases, 0);
        for (const auto& row : rows) CHECK(!row.contains("engine_queued"));

        gen::RestorationDriver driver;
        driver.on_queue_change([&] { front.engine_queue_changed(); });
        struct Bridge final : server::IRestorationGen {
            gen::RestorationDriver& drv;
            explicit Bridge(gen::RestorationDriver& d) : drv(d) {}
            const RadRestorationDecl& info() const override { return drv.info(); }
            int submit(gen::RestorationRequest r, std::string* why) override { return drv.submit(std::move(r), why); }
            int submit(gen::ClipRestorationRequest r, std::string* why) override { return drv.submit(std::move(r), why); }
            int64_t queued() const override { return drv.queued(); }
        } restoration_bridge(driver);
        server::Deps deps;
        deps.restoration = &restoration_bridge;
        server::Server restoration(deps, {});
        front.attach("video", {}, &restoration);
        auto ticket = std::make_shared<gen::RestorationTicket>();
        std::vector<int> depths;
        read_rows([&](const json& row) {
            depths.push_back(row.value("engine_queued", -1));
            CHECK_EQ(row["front_waiting"], 0);
            if (depths.size() == 1) {
                std::string why;
                CHECK_EQ(driver.submit({1, 1, 1, {0, 0, 0}, ticket}, &why), RAD_OK);
            } else if (depths.size() == 2) {
                ticket->cancel.store(true);
                CHECK(driver.next(0) == nullptr);
            } else return false;
            return true;
        });
        CHECK(depths == std::vector<int>({0, 1, 0}));
        CHECK_EQ(ticket->status(), RAD_E_CANCELLED);
        CHECK(front.detach("video", 0));

        server::Server text({}, {});
        front.attach("video", {}, &text);
        read_rows([&](const json& row) {
            CHECK(!row.contains("engine_queued"));
            return false;
        });
        REQUIRE(front.detach("video", 0));

        struct Stream {
            RadStream value = nullptr;
            ~Stream() { if (value) rad_stream_destroy(value); }
        } stream;
        REQUIRE_EQ(rad_stream_create(&stream.value, 0), RAD_OK);
        Program text_program;
        text_program.meta.n_ctx_train = text_program.meta.n_vocab = 64;
        KVGroupInfo attention;
        attention.decl.kind = RAD_KV_FULL;
        attention.block_size = 16;
        text_program.kv_groups.push_back(attention);
        Config cfg;
        cfg.n_spec = 0;
        cfg.max_ctx = cfg.max_tok = 64;
        cfg.max_seqs = 1;
        sched_fake::FakeKV kv;
        kv.setup(text_program.kv_groups, cfg.max_ctx, 32, 1);
        sched_fake::FakePC cache;
        cache.kv = &kv;
        Scheduler scheduler;
        REQUIRE_EQ(scheduler.init(text_program, cfg, &kv, &cache, {{0, stream.value, &text_program}}), RAD_OK);
        scheduler.on_queue_change([&] { front.engine_queue_changed(); });
        server::SchedulerBridge bridge(&scheduler);
        server::Deps text_deps;
        text_deps.sched = &bridge;
        server::Server native_text(text_deps, {});
        front.attach("video", {}, &native_text);
        std::vector<uint64_t> ids;
        depths.clear();
        read_rows([&](const json& row) {
            depths.push_back(row.value("engine_queued", -1));
            CHECK_EQ(row["front_waiting"], 0);
            if (depths.size() == 1) {
                std::vector<Request> batch(2);
                for (auto& request : batch) {
                    request.prompt = {1, 2};
                    request.max_tokens = 4;
                }
                bridge.submit_all(batch, &ids);
            } else if (depths.size() == 2) {
                httplib::Client reader("127.0.0.1", front.port());
                const auto current = reader.Get("/admin/fleet");
                CHECK(current);
                if (!current) return false;
                const auto model = json::parse(current->body)["models"][0];
                CHECK_EQ(model["engine_queued"], 2);
                CHECK_EQ(model["waiting"], 0);
                CHECK(scheduler.step());
            } else if (depths.size() == 3) bridge.cancel(ids.back());
            else return false;
            return true;
        });
        CHECK(depths == std::vector<int>({0, 2, 1, 0}));
        CHECK(front.detach("video", 0));
        REQUIRE_EQ(rad_stream_sync(stream.value), RAD_OK);
        scheduler.fini();

        ShapeQueue shape;
        Program program;
        auto& decl = program.shape_gen;
        decl.enc_patch = decl.enc_size = 2;
        decl.max_lanes = 2;
        decl.max_steps = decl.default_steps = 2;
        decl.min_resolution = decl.default_resolution = decl.max_resolution = 8;
        decl.max_query = 16;
        REQUIRE_EQ(shape.driver.init(program, {{0, stream.value}}), RAD_OK);
        shape.driver.on_queue_change([&] { front.engine_queue_changed(); });
        server::Deps shape_deps;
        shape_deps.shapes = &shape;
        server::Server generator(shape_deps, {});
        front.attach("video", {}, &generator);
        std::shared_ptr<gen::ShapeTicket> last;
        depths.clear();
        read_rows([&](const json& row) {
            depths.push_back(row.value("engine_queued", -1));
            CHECK_EQ(row["front_waiting"], 0);
            if (depths.size() <= 3) {
                auto request = std::make_unique<gen::ShapeRequest>();
                request->patches.resize(12);
                last = request->ticket = std::make_shared<gen::ShapeTicket>();
                std::string why;
                CHECK_EQ(shape.submit(std::move(request), &why), RAD_OK);
            } else if (depths.size() == 4) {
                CHECK(shape.driver.next(0));
                CHECK_EQ(rad_stream_sync(stream.value), RAD_OK);
                CHECK_EQ(shape.running(), 2);
                CHECK_EQ(shape.driver.done(), RAD_OK);
            } else if (depths.back() == 1) {
                last->cancel.store(true);
                CHECK(shape.driver.next(1));
                CHECK_EQ(rad_stream_sync(stream.value), RAD_OK);
            } else if (depths.back() == 0) return false;
            return true;
        });
        CHECK(depths == std::vector<int>({0, 1, 2, 3, 1, 0}));
        REQUIRE(last);
        CHECK_EQ(last->status(), RAD_E_CANCELLED);
        CHECK(front.detach("video", 0));
    }
};

}  /* namespace */
}  /* namespace rad::fleet */

TEST(fleet_stream_guards_and_tracks_front_waiters) {
    rad::fleet::FleetActivityTestAccess::run();
}
RAD_TEST_MAIN()
