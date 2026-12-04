// SPDX-License-Identifier: Apache-2.0
// Offline, single-rank entry points for the packaged restoration architecture.
#include "build/startup.h"
#include "gen/restoration_driver.h"
#include "iface.h"
#include "mm/mp4.h"
#include "rad_plugin.h"
#include "runtime/ctx.h"
#include "server/server.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>

using namespace rad;
namespace fs = std::filesystem;

static std::vector<uint8_t> read(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(input), {}};
}

static bool save(const fs::path& path, const void* data, size_t bytes) {
    return data && bool(std::ofstream(path, std::ios::binary).write(static_cast<const char*>(data), bytes));
}

static int still(Ctx& ctx, gen::RestorationDriver& driver, const fs::path& dir) {
    gen::RestorationRequest request;
    request.width = request.height = 16;
    request.factor = 2;
    request.pixels = read(dir / "source.rgb");
    auto ticket = request.ticket = std::make_shared<gen::RestorationTicket>();
    std::string why;
    if (driver.submit(std::move(request), &why) < 0) return 1;
    int step = 0;
    for (auto pass : {RAD_GEN_PASS_COND, RAD_GEN_PASS_DENOISE, RAD_GEN_PASS_DECODE}) {
        const auto* batch = driver.next(step++);
        if (!batch || batch->gen != pass || ctx.run_step(batch) < 0 || ctx.quiesce() < 0) return 1;
        for (const auto& rb : driver.readbacks())
            std::memcpy(rb.host, ctx.buf_ptr(rb.buf), rb.bytes);
        if (driver.done() < 0) return 1;
    }
    gen::Image image;
    bool timeout = false;
    return ticket->next(&image, 0, &timeout) && ticket->finished() && ticket->status() == RAD_OK &&
           image.w == 32 && image.h == 32 && image.ch == 3 && image.px == read(dir / "expected.rgb") ? 0 : 1;
}

static int clip(Ctx& ctx, Program& program, EncodeGeomFn geometry, const fs::path& dir) {
    constexpr int n = 7, h = 16, w = 32, plane = h * w * 3;
    const auto bytes = read(dir / "source.rgb");
    if (bytes.size() != n * plane) return 1;
    const int64_t shape[] = {n, h, w, 3};
    std::array<int32_t, 25> dims{};
    if (!geometry || geometry(RAD_GEN_PASS_VENCODE, shape, dims.data(), dims.size()) != 25 ||
        dims[0] != n || dims[23] != 9 || dims[24] != 3) return 1;
    std::vector<float> staged(bytes.begin(), bytes.end());
    staged.resize(dims[23] * plane);
    for (int i = n; i < dims[23]; ++i)
        std::copy_n(bytes.data() + (n - 1) * plane, plane, staged.data() + i * plane);
    RadVideoGenBatch v{};
    v.enc_pixels = staged.data();
    v.enc_geom_d = dims.data();
    v.enc_frames = dims[23];
    v.enc_height = h;
    v.enc_width = w;
    v.n_chunks = v.n_steps = 1;
    v.n_frames_out = v.geom.frames = n;
    v.geom.lat_frames = dims[24];
    v.geom.lat_h = h / 8;
    v.geom.lat_w = w / 8;
    v.geom.n_text = 58;
    uint32_t seed[] = {519, 0};
    v.seed = seed;
    RadBatch batch{};
    batch.vgen_b = &v;
    batch.n_tok = 6 + 58;
    auto pass = [&](int kind) {
        batch.gen = kind;
        return ctx.run_step(&batch) >= 0 && ctx.quiesce() >= 0;
    };
    auto tensor = [&](const char* name, uint32_t dtype, int rows, int cols) -> void* {
        for (size_t i = 1; i < program.buffers.size(); ++i) {
            const auto& b = program.buffers[i];
            if (b.name == name && b.decl.dtype == dtype && b.decl.rank == 2 &&
                b.decl.shape[0] >= rows && b.decl.shape[1] == cols) return ctx.buf_ptr(i);
        }
        return nullptr;
    };
    auto dump = [&](const char* name, const char* file, int rows, int cols) {
        return save(dir / file, tensor(name, RAD_BF16, rows, cols), rows * cols * sizeof(uint16_t));
    };
    if (pass(RAD_GEN_PASS_VSTEP) || pass(RAD_GEN_PASS_VDECODE) || !pass(RAD_GEN_PASS_VENCODE) ||
        !dump("dit.encoded_lq", "encoded-7.bf16", 24, 16) || pass(RAD_GEN_PASS_VDECODE)) return 1;
    --batch.n_tok;
    if (pass(RAD_GEN_PASS_VSTEP)) return 1;
    ++batch.n_tok;
    if (!pass(RAD_GEN_PASS_VSTEP) || pass(RAD_GEN_PASS_VSTEP) ||
        !dump("dit.x_t", "shared-noise.bf16", 24, 16) ||
        !dump("dit.block31.vid.output", "native-vid.bf16", 6, 2560) ||
        !dump("dit.block31.txt.output", "native-txt.bf16", 58, 2560) ||
        !dump("dit.vid_sample", "velocity.bf16", 24, 16) ||
        !dump("dit.denoised_latent", "endpoint.bf16", 24, 16)) return 1;
    auto* rgb = static_cast<uint8_t*>(tensor("vae.rgb8", RAD_U8, dims[23] * h * w, 3));
    if (!rgb) return 1;
    std::fill_n(rgb, dims[23] * plane, 0xa5);
    ++v.n_chunks;
    if (pass(RAD_GEN_PASS_VDECODE)) return 1;
    --v.n_chunks;
    return pass(RAD_GEN_PASS_VDECODE) && save(dir / "trim.rgb", rgb, n * plane) &&
           dump("vae.decoder.rgb", "decoded.bf16", dims[23] * h * w, 3) &&
           std::all_of(rgb + n * plane, rgb + dims[23] * plane, [](uint8_t x) { return x == 0xa5; }) &&
           !pass(RAD_GEN_PASS_VDECODE) ? 0 : 1;
}

static int clip_request(Ctx& ctx, Program& program, EncodeGeomFn geometry, int factor, const fs::path& dir) {
    std::string why;
    auto failed = [&](int line) {
        std::fprintf(stderr, "Clip request check failed at line %d (%s)\n", line, why.c_str());
        return 1;
    };
    constexpr int count = 7, height = 16, width = 32, plane = height * width * 3;
    const auto input = read(dir / "source.mov");
    const auto resized = read(dir / "resized.rgb");
    if (resized.size() != count * plane) return failed(__LINE__);
    gen::RestorationDriver driver;
    if (driver.init(program, 0, ctx.stream(), geometry) < 0) return failed(__LINE__);
    mm::Video video;
    auto all = [](const mm::VideoInfo& info, const void*) -> std::vector<int64_t> {
        return info.n_frames == count ? std::vector<int64_t>{0, 1, 2, 3, 4, 5, 6} : std::vector<int64_t>{};
    };
    if (mm::decode_video(input.data(), input.size(), all, nullptr, gen::restoration_max_pixels, &video, &why) < 0 ||
        video.info.fps != 12 || video.frames.size() != count) return failed(__LINE__);
    gen::ClipRestorationRequest req;
    req.factor = factor;
    req.fps = video.info.fps;
    req.seed = 519;
    req.frames = std::move(video.frames);
    auto ticket = req.ticket = std::make_shared<gen::VideoTicket>();
    ++req.frames.back().h;
    if (driver.submit(req, &why) >= 0) return failed(__LINE__);
    --req.frames.back().h;
    req.frames.push_back(req.frames.back());
    if (driver.submit(req, &why) >= 0) return failed(__LINE__);
    req.frames.pop_back();
    if (driver.submit(req, &why) < 0 || driver.submit(req, &why) != RAD_E_STATE) return failed(__LINE__);
    ticket->cancel.store(true);
    if (driver.next(0) || ticket->status() != RAD_E_CANCELLED || driver.queued() || driver.running()) return failed(__LINE__);
    ticket = req.ticket = std::make_shared<gen::VideoTicket>();
    if (driver.submit(std::move(req), &why) < 0 || driver.queued() != 1) return failed(__LINE__);
    int step = 0;
    for (int pass : {RAD_GEN_PASS_VENCODE, RAD_GEN_PASS_VSTEP, RAD_GEN_PASS_VDECODE}) {
        const auto* batch = driver.next(step++);
        if (!batch || batch != driver.batch_for(0) || batch->gen != pass ||
            driver.running() != 1 || driver.queued()) return failed(__LINE__);
        if (pass == RAD_GEN_PASS_VENCODE) {
            if (ctx.quiesce() < 0) return failed(__LINE__);
            const auto* v = batch->vgen_b;
            if (v->enc_frames != 9 || v->enc_width != width || v->enc_height != height ||
                !std::equal(resized.begin(), resized.end(), v->enc_pixels)) return failed(__LINE__);
            for (int f = count; f < v->enc_frames; ++f)
                if (!std::equal(resized.end() - plane, resized.end(), v->enc_pixels + f * plane)) return failed(__LINE__);
        }
        if (ctx.run_step(batch) < 0) return failed(__LINE__);
        for (const auto& rb : driver.readbacks())
            if (rad_memcpy_async(rb.host, ctx.buf_ptr(rb.buf), rb.bytes, ctx.stream()) < 0) return failed(__LINE__);
        if (ctx.quiesce() < 0 || driver.done() < 0) return failed(__LINE__);
    }
    gen::VideoEvent event;
    if (!ticket->next(&event, 0, nullptr) || event.kind != gen::VideoEvent::FRAMES ||
        event.first || event.n != count || event.rgb.size() != count * plane || ticket->frames != count ||
        ticket->width != width || ticket->height != height || ticket->fps != 12 ||
        !ticket->finished() || ticket->status() != RAD_OK || driver.queued() || driver.running() ||
        !save(dir / "result.rgb", event.rgb.data(), event.rgb.size())) return failed(__LINE__);
    mm::Mp4Writer writer;
    std::string mp4;
    if (writer.open(width, height, 12, 1, 0, 0, &why) < 0 ||
        writer.add_frames(event.rgb.data(), event.n, &why) < 0 || writer.finish(&mp4, &why) < 0 ||
        !save(dir / "result.mp4", mp4.data(), mp4.size())) return failed(__LINE__);
    mm::Video delivered;
    if (mm::decode_video(reinterpret_cast<const uint8_t*>(mp4.data()), mp4.size(), all, nullptr,
                         gen::restoration_max_pixels, &delivered, &why) < 0 ||
        delivered.info.fps != 12 || delivered.info.w != width || delivered.info.h != height ||
        delivered.frames.size() != count) return failed(__LINE__);
    return factor == 2 ? still(ctx, driver, dir.parent_path() / "still") : 0;
}

static int public_api(Program& program, Ctx* ctx, RadStream stream, EncodeGeomFn geometry, const fs::path& dir) {
    namespace http = rad::server;
    gen::RestorationDriver driver;
    if (driver.init(program, 0, stream, geometry) < 0) return 1;
    http::Deps deps;
    deps.restoration = &driver;
    http::ServerOptions options;
    options.model_id = "seedvr2";
    http::Server server(deps, options);
    const auto& router = server.router();
    const auto caps = Json::parse(server.capabilities_json())["restoration"]["video"];
    if (caps["max_frames"] != 7 || caps["size_multiple"] != 16 ||
        caps["audio"] != true || caps["audio_codec"] != "aac-lc") return 1;
    auto submit = [&](const char* file, const char* key, int scale = 2) {
        const auto bytes = read(dir / file);
        http::HttpRequest req;
        req.path = "/v1/upscales";
        req.method = "POST";
        req.headers["Idempotency-Key"] = key;
        req.form = {{"model", "", "", "seedvr2"}, {"scale", "", "", std::to_string(scale)},
                    {"source", file, "", {bytes.begin(), bytes.end()}}};
        if (std::string_view(file) != "source.png") req.form.push_back({"seed", "", "", "519"});
        return router.dispatch(req);
    };
    auto await = [&](auto predicate) {
        for (int i = 0; i < 2000; ++i) {
            if (predicate()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        return false;
    };
    const auto expected = read(dir / "expected.rgb");
    const auto still_rgb = read(dir / "still.rgb");
    for (auto [source, reason] : {std::pair{"audio.mov", "audio"}, {"vfr.mov", "timing"}, {"long.mov", "limit"},
                                  {"ambiguous.mov", "AAC"}, {"offset.mov", "zero-based"}}) {
        auto r = submit(source, source);
        if (r.status != 400 || r.body.find(reason) == std::string::npos) {
            std::fprintf(stderr, "%s: %s\n", source, r.body.c_str());
            return 1;
        }
    }
    if (submit("source.mov", "unaligned", 1).status != 400 || submit("source.mov", "too-wide", 4).status != 400)
        return 1;
    for (auto [file, key] : {std::pair{"fractional.mov", "cancel"}, {"fractional.mov", "fractional"},
                             {"source.mov", "video"}, {"aac.mov", "aac"}, {"aac-last.mov", "aac-last"}, {"source.png", "image"}}) {
        const bool cancel = std::string_view(key) == "cancel";
        const bool fractional = std::string_view(key) == "fractional";
        const bool image = std::string_view(file) == "source.png";
        if (ctx && (fractional || std::string_view(key) == "aac-last")) continue;
        const auto accepted = submit(file, key);
        if (accepted.status != 202) { std::fprintf(stderr, "%s\n", accepted.body.c_str()); return 1; }
        const auto job = Json::parse(accepted.body);
        const std::string path = "/v1/upscales/" + job["id"].get<std::string>();
        if (!await([&]{ return driver.queued() == 1; }) ||
            router.call("GET", path + "/content").status != 409) return 1;
        if (cancel) {
            if (job["fps_num"] != 24000 || job["fps_den"] != 1001 ||
                router.call("DELETE", path).status != 202 || driver.next(0) ||
                !await([&]{ return Json::parse(router.call("GET", path).body)["status"] == "cancelled"; }))
                return 1;
            continue;
        }
        if (submit(file, key).status != 202 || submit(file, key, 1).status != 409 ||
            submit(file, "busy").status != 429) return 1;
        for (int step = 0; step < 3; ++step) {
            const auto* b = driver.next(step);
            if (!b || (ctx && ctx->run_step(b) < 0)) return 1;
            for (const auto& rb : driver.readbacks()) {
                if (ctx) {
                    if (rad_memcpy_async(rb.host, ctx->buf_ptr(rb.buf), rb.bytes, stream) < 0) return 1;
                } else if (image) {
                    if (rb.bytes != int64_t(still_rgb.size() * sizeof(uint16_t))) return 1;
                    std::transform(still_rgb.begin(), still_rgb.end(), static_cast<uint16_t*>(rb.host),
                                   [](uint8_t v) { return rad_f32_to_bf16(v * (2.0f / 255) - 1); });
                } else {
                    // Exercise transport and muxing from the certified RGB payload without running model layers.
                    if (expected.size() != size_t(rb.bytes)) return 1;
                    std::memcpy(rb.host, expected.data(), expected.size());
                }
            }
            if (rad_stream_sync(stream) < 0 || driver.done() < 0) return 1;
        }
        if (!await([&]{ return Json::parse(router.call("GET", path).body)["status"] == "completed"; })) {
            std::fprintf(stderr, "%s\n", router.call("GET", path).body.c_str()); return 1;
        }
        const auto content = router.call("GET", path + "/content");
        if (content.status != 200 || content.content_type != (image ? "image/png" : "video/mp4")) return 1;
        const auto* bytes = reinterpret_cast<const uint8_t*>(content.body.data());
        std::string why;
        if (image) {
            mm::Frame restored;
            if (mm::decode_image(bytes, content.body.size(), gen::restoration_max_pixels, &restored, &why) < 0 ||
                restored.w != 32 || restored.h != 32 || restored.rgb != still_rgb) return 1;
        } else if (std::string_view(key).starts_with("aac")) {
            if (job["frames"] != 7 || job["fps_num"] != 12 || job["fps_den"] != 1 ||
                !save(dir / (std::string(key) + ".mp4"), bytes, content.body.size())) return 1;
        } else if (fractional) {
            int num = 0, den = 0;
            std::vector<mm::Frame> frames;
            if (mm::decode_restoration_clip(bytes, content.body.size(), 7, 32, gen::restoration_max_pixels,
                                            &frames, &num, &den, &why) < 0 ||
                frames.size() != 7 || num != 24000 || den != 1001) return 1;
        } else {
            const auto gold = read(dir / "expected.mp4");
            if (job["frames"] != 7 || job["width"] != 32 || job["height"] != 16 || job["fps_num"] != 12 ||
                job["fps_den"] != 1 || content.body.size() != gold.size() ||
                !std::equal(gold.begin(), gold.end(), bytes) ||
                !save(dir / (ctx ? "api.mp4" : "transport.mp4"), bytes, content.body.size())) return 1;
        }
        if (router.call("DELETE", path).status != 200 || router.call("GET", path).status != 404) return 1;
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    const std::string mode = argv[3];
    if (mode != "still" && mode != "clip" && mode != "request1" && mode != "request2" && mode != "api" && mode != "api-transport") return 2;
    RadDeviceProps props{};
    if (rad_dev_props(0, &props) < 0 || !props.is_host_backend) return 2;
    RadFile file;
    if (file.open(argv[1]) < 0) return 1;
    LoadedPlugins plugins;
    if (rad_tools_load_plugins(argv[2], {"ref"}, file.str(file.header().arch_id), "", &plugins) < 0) return 1;
    ContainerMeta meta(file);
    RadBuildCtx build{};
    build.max_tok = mode == "still" ? 4 : 70;
    build.world_size = 1;
    build.scope = "";
    Program program;
    if (rad_tools_declare(plugins, meta.meta, build, &program, {}, nullptr, rad_container_sources(file)) < 0) return 1;
    for (size_t i = 1; i < program.weights.size(); ++i) {
        auto& weight = program.weights[i];
        const auto* entry = file.find(weight.name);
        if (!entry || !weight.identity || weight.logical_bytes != int64_t(entry->bytes)) return 1;
        weight.ptr = const_cast<uint8_t*>(file.data(*entry));
    }
    CtxDesc desc;
    desc.program = &program;
    desc.registry = &rad_tools_registry();
    desc.arch_step = desc.registry->plugin(plugins.arch_plugin)->arch_step;
    const auto geometry = rad_tools_encode_geom(plugins);
    if (mode == "api-transport") {
        RadStream stream = nullptr;
        if (rad_stream_create(&stream, 0) < 0) return 1;
        const int result = public_api(program, nullptr, stream, geometry, argv[4]);
        rad_stream_destroy(stream);
        return result;
    }
    Ctx ctx;
    if (ctx.init(desc) < 0 || ctx.bind_thread() < 0) return 1;
    if (mode == "api") return public_api(program, &ctx, ctx.stream(), geometry, argv[4]);
    if (mode == "still") {
        gen::RestorationDriver driver;
        return driver.init(program, 0, ctx.stream(), geometry) < 0 ? 1 : still(ctx, driver, argv[4]);
    }
    if (mode == "clip") return clip(ctx, program, geometry, argv[4]);
    return clip_request(ctx, program, geometry, mode == "request1" ? 1 : 2, argv[4]);
}
