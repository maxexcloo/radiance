// SPDX-License-Identifier: Apache-2.0
// Offline, single-rank entry points for the packaged restoration architecture.
#include "build/startup.h"
#include "gen/restoration_driver.h"
#include "iface.h"
#include "mm/mp4.h"
#include "runtime/ctx.h"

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

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    const std::string mode = argv[3];
    if (mode != "still" && mode != "clip" && mode != "request1" && mode != "request2") return 2;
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
    Ctx ctx;
    if (ctx.init(desc) < 0 || ctx.bind_thread() < 0) return 1;
    const auto geometry = rad_tools_encode_geom(plugins);
    if (mode == "still") {
        gen::RestorationDriver driver;
        return driver.init(program, 0, ctx.stream(), geometry) < 0 ? 1 : still(ctx, driver, argv[4]);
    }
    if (mode == "clip") return clip(ctx, program, geometry, argv[4]);
    return clip_request(ctx, program, geometry, mode == "request1" ? 1 : 2, argv[4]);
}
