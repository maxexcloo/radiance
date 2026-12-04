// SPDX-License-Identifier: Apache-2.0
// Offline CPU qualification: map one converted shard, run its declared VSTEP, then release it.
#include "build/startup.h"
#include "format/safetensors.h"
#include "runtime/ctx.h"
#include "iface.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>
#include <sys/resource.h>

#include "temporal_windows.h"

using namespace rad;
using Matrix = std::vector<uint16_t>;
namespace fs = std::filesystem;

static bool write_bytes(const fs::path& path, const void* data, size_t bytes) {
    return data && bool(std::ofstream(path, std::ios::binary).write(static_cast<const char*>(data), bytes));
}

static bool read_bytes(const fs::path& path, void* data, size_t bytes) {
    return data && fs::file_size(path) == bytes &&
           bool(std::ifstream(path, std::ios::binary).read(static_cast<char*>(data), bytes));
}

static void* buffer(Ctx& ctx, const Program& program, const std::string& name, uint32_t dtype,
                    int64_t rows, int channels) {
    for (size_t i = 1; i < program.buffers.size(); ++i) {
        const auto& b = program.buffers[i];
        if (b.name == name && b.decl.dtype == dtype && b.decl.rank == 2 &&
            b.decl.shape[0] >= rows && b.decl.shape[1] == channels) return ctx.buf_ptr(i);
    }
    return nullptr;
}

static int initialise(Ctx& ctx, Program& program, const LoadedPlugins& plugins) {
    CtxDesc desc;
    desc.program = &program;
    desc.registry = &rad_tools_registry();
    desc.arch_step = desc.registry->plugin(plugins.arch_plugin)->arch_step;
    return ctx.init(desc) < 0 || ctx.bind_thread() < 0 ? 1 : 0;
}

static int run_block(const LoadedPlugins& plugins, const fs::path& path, int index, const RadBuildCtx& build,
                     const RadBatch& batch, Matrix& video, Matrix& text) {
    SafeTensorsFile checkpoint;
    if (checkpoint.open(path.string()) < 0) return 1;
    // These converted shards contain plain BF16 weights and a plain F32 rotary table.
    WeightSourceFn sources = [&](const std::string& name, const Program&, WeightSource* out) {
        const auto* tensor = checkpoint.find(name);
        if (!tensor) return RAD_E_NOTFOUND;
        if ((tensor->dtype != RAD_BF16 && tensor->dtype != RAD_F32) || tensor->shape.size() > RAD_MAX_RANK)
            return RAD_E_SHAPE;
        out->enc = rad_enc_plain(tensor->dtype);
        out->rank = tensor->shape.size();
        std::copy(tensor->shape.begin(), tensor->shape.end(), out->shape);
        return RAD_OK;
    };
    const auto first = std::to_string(index);
    const char* keys[] = {"seedvr2.first_block", "seedvr2.block_count"};
    const char* values[] = {first.c_str(), "1"};
    RadModelMeta meta{};
    meta.n_kv = 2;
    meta.kv_key = keys;
    meta.kv_val = values;
    Program program;
    if (rad_tools_declare(plugins, meta, build, &program, {}, nullptr, sources) < 0) return 1;
    for (size_t i = 1; i < program.weights.size(); ++i) {
        auto& w = program.weights[i];
        const auto* weight = checkpoint.find(w.name);
        if (!w.identity || !weight || weight->bytes != uint64_t(w.logical_bytes))
            return 1;
        w.ptr = const_cast<uint8_t*>(weight->data);
    }
    Ctx ctx;
    if (initialise(ctx, program, plugins)) return 1;
    auto tensor = [&](const std::string& name, const Matrix& x) {
        return buffer(ctx, program, name, RAD_BF16, x.size() / 2560, 2560);
    };
    auto* vi = tensor("dit.hidden", video);
    auto* ti = tensor("dit.txt_hidden", text);
    const auto prefix = "dit.block" + first;
    auto* vo = tensor(prefix + ".vid.output", video);
    auto* to = tensor(prefix + ".txt.output", text);
    if (!vi || !ti || !vo || !to) return 1;
    std::memcpy(vi, video.data(), video.size() * sizeof(uint16_t));
    std::memcpy(ti, text.data(), text.size() * sizeof(uint16_t));
    if (ctx.run_step(&batch) < 0 || ctx.quiesce() < 0) return 1;
    std::memcpy(video.data(), vo, video.size() * sizeof(uint16_t));
    std::memcpy(text.data(), to, text.size() * sizeof(uint16_t));
    return 0;
}

static int stream(const LoadedPlugins& plugins, const fs::path& model, const std::array<int32_t, 3>& grid,
                  int count, Matrix& video, Matrix& text) {
    if (count < 1 || count > 32) return 2;
    RadBuildCtx build{};
    build.scope = "";
    build.world_size = 1;
    int rows = 0;
    for (bool shifted : {false, true}) {
        auto plan = seedvr2::temporal_windows(grid, shifted, 58, 128, INT32_MAX);
        if (plan.rows.empty()) return 2;
        rows = plan.rows.size();
        build.max_tok = std::max<int64_t>(build.max_tok, plan.joint.size());
    }
    if (video.size() != size_t(rows) * 2560) return 2;
    text.resize(58 * 2560);
    std::unordered_map<std::string, std::string> owners;
    if (st_load_index((model / "model.safetensors.index.json").string(), &owners) < 0) return 1;
    SafeTensorsFile positive;
    if (positive.open((model / owners.at("dit.positive_hidden")).string()) < 0) return 1;
    const auto* fixed = positive.find("dit.positive_hidden");
    if (!fixed || fixed->dtype != RAD_BF16 || fixed->shape != std::vector<int64_t>{58, 2560}) return 1;
    std::memcpy(text.data(), fixed->data, text.size() * sizeof(uint16_t));
    RadVideoGenBatch clip{};
    clip.n_steps = 1;
    clip.geom.n_text = 58;
    clip.geom.lat_frames = grid[0];
    clip.geom.lat_h = 2 * grid[1];
    clip.geom.lat_w = 2 * grid[2];
    RadBatch batch{};
    batch.gen = RAD_GEN_PASS_VSTEP;
    batch.n_tok = rows + clip.geom.n_text;
    batch.vgen_b = &clip;
    for (int i = 0; i < count; ++i) {
        const auto key = "dit.block" + std::to_string(i) + ".rotary_coefficients";
        if (run_block(plugins, model / owners.at(key), i, build, batch, video, text) != 0) {
            std::fprintf(stderr, "Native VSTEP failed at layer %d\n", i);
            return 1;
        }
    }
    return 0;
}

static bool save_streams(const fs::path& dir, const Matrix& video, const Matrix& text) {
    return write_bytes(dir / "native-vid.bf16", video.data(), video.size() * sizeof(uint16_t)) &&
           write_bytes(dir / "native-txt.bf16", text.data(), text.size() * sizeof(uint16_t));
}

static int run_clip(const LoadedPlugins& blocks, const LoadedPlugins& sampler, const fs::path& model,
                    const fs::path& bundle, const fs::path& input, const fs::path& output) {
    RadFile vae;
    if (vae.open(bundle.c_str()) < 0) return 1;
    ContainerMeta container(vae);
    auto meta = container.meta;
    std::vector<const char*> keys, values;
    for (int i = 0; i < meta.n_kv; ++i) {
        keys.push_back(meta.kv_key[i]);
        values.push_back(meta.kv_val[i]);
    }
    keys.push_back("fixture.stream_transformer");
    values.push_back("1");
    meta.kv_key = keys.data();
    meta.kv_val = values.data();
    meta.n_kv = keys.size();
    constexpr int h = 16, w = 32, original = 7, padded = 9, plane = h * w * 3;
    constexpr int latent_frames = 3, rows = latent_frames * (h / 16) * (w / 16);
    constexpr size_t latent_bytes = rows * 4 * 16 * sizeof(uint16_t);
    RadBuildCtx build{};
    build.scope = "";
    build.max_tok = padded * h * w / 256;
    build.world_size = 1;
    Program program;
    if (rad_tools_declare(sampler, meta, build, &program, {}, nullptr, rad_container_sources(vae)) < 0) return 1;
    for (size_t i = 1; i < program.weights.size(); ++i) {
        auto& weight = program.weights[i];
        const auto* entry = vae.find(weight.name);
        if (!weight.identity || !entry || entry->bytes != uint64_t(weight.logical_bytes)) return 1;
        weight.ptr = const_cast<uint8_t*>(vae.data(*entry));
    }
    Ctx ctx;
    if (initialise(ctx, program, sampler)) return 1;
    RadVideoGenBatch clip{};
    std::array<int32_t, 25> descriptor{};
    const int64_t shape[] = {original, h, w, 3};
    const auto geometry = rad_tools_encode_geom(sampler);
    if (!geometry || geometry(RAD_GEN_PASS_VENCODE, shape, descriptor.data(), descriptor.size()) != 25 ||
        descriptor[23] != padded || descriptor[24] != latent_frames) return 1;
    std::vector<uint8_t> rgb(original * plane);
    if (!read_bytes(input / "source.rgb", rgb.data(), rgb.size())) return 1;
    std::vector<float> pixels(rgb.begin(), rgb.end());
    pixels.resize(padded * plane);
    for (int i = original; i < padded; ++i)
        std::copy_n(rgb.data() + (original - 1) * plane, plane, pixels.data() + i * plane);
    clip.enc_pixels = pixels.data();
    clip.enc_geom_d = descriptor.data();
    clip.enc_width = w;
    clip.enc_height = h;
    clip.enc_frames = padded;
    clip.n_chunks = clip.n_steps = 1;
    clip.geom.frames = original;
    clip.geom.lat_frames = latent_frames;
    clip.geom.lat_h = h / 8;
    clip.geom.lat_w = w / 8;
    clip.geom.n_text = 58;
    RadBatch batch{};
    batch.vgen_b = &clip;
    auto run = [&](int pass) {
        batch.gen = pass;
        return ctx.run_step(&batch) >= 0 && ctx.quiesce() >= 0;
    };
    auto latent = [&](const char* name) { return buffer(ctx, program, name, RAD_BF16, 4 * rows, 16); };
    if (!run(RAD_GEN_PASS_VENCODE) ||
        !write_bytes(output / "encoded-7.bf16", latent("dit.encoded_lq"), latent_bytes)) return 1;
    auto* noise = latent("dit.x_t");
    batch.n_tok = rows + clip.geom.n_text;
    if (!read_bytes(input / "shared-noise.bf16", noise, latent_bytes) ||
        !write_bytes(output / "shared-noise.bf16", noise, latent_bytes) || !run(RAD_GEN_PASS_VSTEP)) return 1;
    Matrix video(rows * 2560), text;
    const size_t hidden_bytes = video.size() * sizeof(uint16_t);
    auto* projected = buffer(ctx, program, "fixture.projected", RAD_BF16, rows, 2560);
    auto* hidden = buffer(ctx, program, "fixture.post_transformer", RAD_BF16, rows, 2560);
    if (!hidden || !write_bytes(output / "projected.bf16", projected, hidden_bytes)) return 1;
    std::memcpy(video.data(), projected, hidden_bytes);
    clip.n_frames_out = original;
    if (run(RAD_GEN_PASS_VDECODE)) return 1;
    clip.step = 1;
    if (run(RAD_GEN_PASS_VSTEP)) return 1;
    clip.step = 0;
    if (stream(blocks, model, {latent_frames, h / 16, w / 16}, 32, video, text) ||
        !save_streams(output, video, text)) return 1;
    std::memcpy(hidden, video.data(), hidden_bytes);
    if (ctx.bind_thread() < 0 || !run(RAD_GEN_PASS_VSTEP) ||
        !write_bytes(output / "velocity.bf16", latent("dit.vid_sample"), latent_bytes) ||
        !write_bytes(output / "endpoint.bf16", latent("dit.denoised_latent"), latent_bytes)) return 1;
    auto* result = static_cast<uint8_t*>(buffer(ctx, program, "vae.rgb8", RAD_U8, padded * h * w, 3));
    auto* decoded = buffer(ctx, program, "vae.decoder.rgb", RAD_BF16, padded * h * w, 3);
    if (!result) return 1;
    std::fill_n(result, padded * plane, 0xa5);
    return run(RAD_GEN_PASS_VDECODE) && write_bytes(output / "trim.rgb", result, original * plane) &&
           write_bytes(output / "decoded.bf16", decoded, padded * plane * sizeof(uint16_t)) &&
           std::all_of(result + original * plane, result + padded * plane, [](uint8_t b) { return b == 0xa5; }) ? 0 : 1;
}

int main(int argc, char** argv) {
    const bool clip = argc == 7 && std::string(argv[3]) == "--clip";
    if (!clip && argc != 9) return 2;
    RadDeviceProps props{};
    if (rad_dev_props(0, &props) < 0 || !props.is_host_backend) return 2;
    LoadedPlugins blocks;
    if (rad_tools_load_plugins(argv[1], {"ref"}, "seedvr2_3b_nadit_block", "", &blocks) < 0) return 1;
    if (clip) {
        LoadedPlugins sampler;
        if (rad_tools_load_plugins(argv[1], {"ref"}, "seedvr2_temporal_sampler_fixture", "", &sampler) < 0 ||
            run_clip(blocks, sampler, argv[2], argv[4], argv[5], argv[6])) return 1;
    } else {
        const std::array<int32_t, 3> grid{std::stoi(argv[5]), std::stoi(argv[6]), std::stoi(argv[7])};
        const fs::path input = argv[3];
        const auto bytes = fs::file_size(input);
        Matrix video(bytes / sizeof(uint16_t)), text;
        if (bytes % sizeof(uint16_t) || !read_bytes(input, video.data(), bytes) ||
            stream(blocks, argv[2], grid, std::stoi(argv[8]), video, text) ||
            !save_streams(argv[4], video, text)) return 1;
    }
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) std::fprintf(stderr, "Peak RSS %ld KiB\n", usage.ru_maxrss);
    return 0;
}
