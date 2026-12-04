// SPDX-License-Identifier: Apache-2.0
// Offline, single-rank entry points for the packaged restoration architecture.
#include "build/startup.h"
#include "gen/restoration_driver.h"
#include "iface.h"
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

static int still(Ctx& ctx, Program& program, const fs::path& dir) {
    gen::RestorationDriver driver;
    gen::RestorationRequest request;
    request.width = request.height = 16;
    request.factor = 2;
    request.pixels = read(dir / "source.rgb");
    auto ticket = request.ticket = std::make_shared<gen::RestorationTicket>();
    std::string why;
    if (driver.init(program, 0, ctx.stream()) < 0 || driver.submit(std::move(request), &why) < 0) return 1;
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

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    const std::string mode = argv[3];
    if (mode != "still" && mode != "clip") return 2;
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
    return mode == "still" ? still(ctx, program, argv[4]) : clip(ctx, program, rad_tools_encode_geom(plugins), argv[4]);
}
