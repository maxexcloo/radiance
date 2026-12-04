// SPDX-License-Identifier: Apache-2.0
// Host fixture for a converted seedvr2_still_vae bundle. Only this fixture bypasses the sampler.
#include "build/startup.h"
#include "runtime/ctx.h"
#include "iface.h"
#include "rad_device.h"
#include "rad_plugin.h"

#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

using namespace rad;

int main(int argc, char** argv) {
    const bool sampler = argc == 5 && std::strcmp(argv[4], "--sampler") == 0;
    const bool head = argc == 5 && std::strcmp(argv[4], "--visual-head") == 0;
    if (argc != 4 && !sampler && !head) return 2;
    const std::filesystem::path fixture = argv[3];
    RadDeviceProps props{};
    if (rad_dev_props(0, &props) < 0 || !props.is_host_backend) return 2;
    RadFile model;
    if (model.open(argv[1]) < 0) return 1;
    LoadedPlugins plugins;
    const char* arch = head ? "seedvr2_visual_head_fixture" : sampler ? "seedvr2_sampler_fixture" : "seedvr2_still_vae";
    if (rad_tools_load_plugins(argv[2], {"ref"}, arch, "", &plugins) < 0) return 1;
    const int h = head ? 32 : 16, w = head ? 48 : 32;
    const int max_patches = h * w / 256 + 1;
    const int latent_capacity = 4 * max_patches, pixel_capacity = 256 * max_patches;
    RadBuildCtx build{};
    build.max_tok = max_patches;
    build.world_size = 1;
    build.scope = "";
    ContainerMeta meta(model);
    Program program;
    if (rad_tools_declare(plugins, meta.meta, build, &program, {}, nullptr, rad_container_sources(model)) < 0) return 1;
    for (size_t i = 1; i < program.weights.size(); ++i) {
        auto& w = program.weights[i];
        const auto* entry = model.find(w.name);
        if (!entry || !w.identity || w.logical_bytes != static_cast<int64_t>(entry->bytes)) return 1;
        w.ptr = const_cast<uint8_t*>(model.data(*entry));
    }
    CtxDesc desc;
    desc.program = &program;
    desc.registry = &rad_tools_registry();
    desc.arch_step = desc.registry->plugin(plugins.arch_plugin)->arch_step;
    Ctx ctx;
    if (ctx.init(desc) < 0 || ctx.bind_thread() < 0) return 1;
    auto buffer = [&](const char* name, uint32_t dtype, int64_t capacity, int channels, int kind) -> void* {
        for (size_t i = 1; i < program.buffers.size(); ++i) {
            const auto& b = program.buffers[i];
            if (b.name == name && b.decl.dtype == dtype && b.decl.kind == kind &&
                b.decl.shape[0] == capacity && b.decl.rank == (channels ? 2u : 1u) &&
                (!channels || b.decl.shape[1] == channels))
                return ctx.buf_ptr(i);
        }
        return nullptr;
    };
    auto* encoded = buffer("dit.encoded_lq", RAD_BF16, latent_capacity, 16, RAD_BUF_PERSIST);
    auto* denoised = buffer("dit.denoised_latent", RAD_BF16, latent_capacity, 16, RAD_BUF_PERSIST);
    auto* rgb = buffer("vae.rgb8", RAD_U8, pixel_capacity, 3, RAD_BUF_PERSIST);
    auto* decoded = buffer("vae.decoder.rgb", RAD_BF16, pixel_capacity, 3, RAD_BUF_TRANSIENT);
    if (!decoded || !encoded || !denoised || encoded == denoised || !rgb) return 1;

    std::vector<uint8_t> source(h * w * 3);
    if (!std::ifstream(fixture / "input.rgb", std::ios::binary).read(reinterpret_cast<char*>(source.data()),
                                                                     source.size())) return 1;
    std::vector<uint16_t> normalised(source.size());
    for (size_t i = 0; i < source.size(); ++i)
        normalised[i] = rad_f32_to_bf16(2 * (source[i] / 255.0f) - 1);
    int32_t geometry[] = {0, h, w};
    RadGenBatch tile{};
    tile.n_px = 1;
    tile.px = normalised.data();
    tile.px_h = geometry;
    tile.dec_height = h;
    tile.dec_width = w;
    RadBatch batch{};
    batch.gen_b = &tile;
    batch.n_tok = h * w / 256;
    const size_t latent_bytes = h / 8 * (w / 8) * 16 * sizeof(uint16_t);
    std::vector<uint8_t> sentinel(latent_bytes, 0xa5);
    std::memcpy(denoised, sentinel.data(), latent_bytes);
    batch.gen = RAD_GEN_PASS_COND;
    if (ctx.run_step(&batch) < 0 || ctx.quiesce() < 0) return 1;

    if (std::memcmp(denoised, sentinel.data(), latent_bytes) != 0) return 1;
    auto save = [&](const char* name, const void* data, size_t size) {
        std::ofstream file(fixture / name, std::ios::binary);
        return bool(file.write(static_cast<const char*>(data), size));
    };
    if (head) {
        auto* hidden = buffer("fixture.post_transformer", RAD_BF16, max_patches, 2560, RAD_BUF_PERSIST);
        auto* velocity = buffer("dit.vid_sample", RAD_BF16, latent_capacity, 16, RAD_BUF_TRANSIENT);
        auto* noise = buffer("dit.x_t", RAD_BF16, latent_capacity, 16, RAD_BUF_PERSIST);
        if (!hidden || !velocity || !noise) return 1;
        if (!std::ifstream(fixture / "post-transformer.bf16", std::ios::binary).read(static_cast<char*>(hidden),
                batch.n_tok * 2560 * sizeof(uint16_t)) ||
            !std::ifstream(fixture / "shared-noise.bf16", std::ios::binary).read(static_cast<char*>(noise), latent_bytes))
            return 1;
        batch.gen = RAD_GEN_PASS_DENOISE;
        if (ctx.run_step(&batch) < 0 || ctx.quiesce() < 0) return 1;
        if (!save("velocity.bf16", velocity, latent_bytes) || !save("endpoint.bf16", denoised, latent_bytes)) return 1;
    } else if (sampler) {
        auto* noise = buffer("dit.x_t", RAD_BF16, latent_capacity, 16, RAD_BUF_PERSIST);
        auto* velocity = buffer("fixture.vid_sample", RAD_BF16, latent_capacity, 16, RAD_BUF_PERSIST);
        auto* timestep = buffer("dit.timestep", RAD_BF16, 1, 0, RAD_BUF_PERSIST);
        auto* hidden = buffer("fixture.hidden", RAD_BF16, max_patches, 2560, RAD_BUF_PERSIST);
        if (!noise || !velocity || !timestep || !hidden) return 1;
        if (!std::ifstream(fixture / "velocity.bf16", std::ios::binary).read(static_cast<char*>(velocity), latent_bytes))
            return 1;
        std::array<uint32_t, 2> seed{384, 0};
        tile.seed = seed.data();
        batch.gen = RAD_GEN_PASS_DENOISE;
        auto run = [&] { return ctx.run_step(&batch) >= 0 && ctx.quiesce() >= 0; };
        if (!run()) return 1;
        std::vector<uint8_t> first(latent_bytes), endpoint(latent_bytes);
        std::memcpy(first.data(), noise, latent_bytes);
        std::memcpy(endpoint.data(), denoised, latent_bytes);
        const size_t hidden_bytes = batch.n_tok * 2560 * sizeof(uint16_t);
        if (!save("native-noise.bf16", noise, latent_bytes) || !save("native-latent.bf16", denoised, latent_bytes) ||
            !save("native-projected.bf16", hidden, hidden_bytes))
            return 1;
        if (!run() || std::memcmp(first.data(), noise, latent_bytes) != 0 ||
            std::memcmp(endpoint.data(), denoised, latent_bytes) != 0) return 1;
        ++seed[1];
        if (!run() || std::memcmp(first.data(), noise, latent_bytes) == 0) return 1;
        tile.seed = nullptr;
        if (!std::ifstream(fixture / "shared-noise.bf16", std::ios::binary).read(static_cast<char*>(noise), latent_bytes))
            return 1;
        if (!run() || *static_cast<uint16_t*>(timestep) != rad_f32_to_bf16(1000)) return 1;
        if (!save("endpoint.bf16", denoised, latent_bytes) || !save("projected.bf16", hidden, hidden_bytes)) return 1;
    } else {
        // Only the VAE round-trip fixture bypasses the sampler.
        std::memcpy(denoised, encoded, latent_bytes);
    }
    batch.gen = RAD_GEN_PASS_DECODE;
    if (ctx.run_step(&batch) < 0 || ctx.quiesce() < 0) return 1;
    if (!save("encoded.bf16", encoded, latent_bytes) || !save("decoded.bf16", decoded, source.size() * 2) ||
        !save("decoded.rgb", rgb, source.size())) return 1;

    if (sampler || head) return 0;
    batch.gen = RAD_GEN_PASS_DENOISE;
    return ctx.run_step(&batch) < 0 ? 0 : 1;
}
