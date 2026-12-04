// SPDX-License-Identifier: Apache-2.0
// Host fixture for a converted seedvr2_still_vae bundle. Only this fixture bypasses the sampler.
#include "build/startup.h"
#include "runtime/ctx.h"
#include "iface.h"
#include "rad_device.h"
#include "rad_plugin.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

using namespace rad;

template <class Lookup>
static int check_video_vae(Ctx& ctx, const std::filesystem::path& fixture, int max_tok, Lookup buffer) {
    constexpr int h = 16, w = 16, frames = 9;
    std::vector<uint8_t> bytes(frames * h * w * 3);
    if (!std::ifstream(fixture / "source.rgb", std::ios::binary)
            .read(reinterpret_cast<char*>(bytes.data()), bytes.size())) return 1;
    std::vector<float> pixels(bytes.begin(), bytes.end());
    auto* encoded = static_cast<uint16_t*>(buffer("dit.encoded_lq", RAD_BF16, max_tok * 4, 16, RAD_BUF_PERSIST));
    auto* denoised = static_cast<uint16_t*>(buffer("dit.denoised_latent", RAD_BF16, max_tok * 4, 16, RAD_BUF_PERSIST));
    auto* rgb = static_cast<char*>(buffer("vae.rgb8", RAD_U8, max_tok * 1024, 3, RAD_BUF_PERSIST));
    if (!encoded || !denoised || encoded == denoised || !rgb) return 1;
    auto save = [&](const std::string& name, const void* ptr, size_t n) {
        return bool(std::ofstream(fixture / name, std::ios::binary).write(static_cast<const char*>(ptr), n));
    };
    RadVideoGenBatch clip{};
    clip.n_chunks = 1;
    clip.enc_height = h;
    clip.enc_width = w;
    clip.enc_pixels = pixels.data();
    RadBatch batch{};
    batch.vgen_b = &clip;
    const std::vector<uint16_t> sentinel(max_tok * 4 * 16, 0xa5a5);
    for (int length : {frames, 5, 1}) {
        batch.gen = RAD_GEN_PASS_VENCODE;
        clip.enc_frames = length;
        clip.n_chunks = 2;  // Decode chunk metadata is independent of the complete VENCODE volume.
        std::copy(sentinel.begin(), sentinel.end(), encoded);
        std::copy(sentinel.begin(), sentinel.end(), denoised);
        if (ctx.run_step(&batch) < 0 || ctx.quiesce() < 0) return 1;
        for (int level = 1; level <= 3; ++level) {
            const auto name = "vae.encoder.down_blocks." + std::to_string(level) + ".grid";
            auto* grid = static_cast<int32_t*>(buffer(name.c_str(), RAD_I32, 3, 0, RAD_BUF_PERSIST));
            if (!grid || grid[0] != 1 + ((length - 1) >> (level - 1)) ||
                grid[1] != (h >> level) || grid[2] != (w >> level)) return 1;
        }
        const int latent_frames = (length - 1) / 4 + 1;
        const int elements = latent_frames * (h / 8) * (w / 8) * 16;
        if (!std::equal(sentinel.begin() + elements, sentinel.end(), encoded + elements) ||
            !std::equal(sentinel.begin(), sentinel.end(), denoised)) return 1;
        if (!save("encoded-" + std::to_string(length) + ".bf16", encoded, elements * sizeof(uint16_t))) return 1;
        if (length != frames) continue;
        // Test-only sampler bypass between separate, scaled latent endpoints.
        std::copy_n(encoded, elements, denoised);
        batch.gen = RAD_GEN_PASS_VDECODE;
        clip.n_chunks = 1;
        clip.geom.lat_frames = latent_frames;
        clip.geom.lat_h = h / 8;
        clip.geom.lat_w = w / 8;
        if (ctx.run_step(&batch) < 0 || ctx.quiesce() < 0 || !save("bypass.rgb", rgb, bytes.size())) return 1;
    }
    for (int invalid_length : {6, 13}) {
        clip.enc_frames = invalid_length;
        if (ctx.run_step(&batch) >= 0) return 1;
    }
    batch.gen = RAD_GEN_PASS_VDECODE;
    clip.n_chunks = 2;
    clip.chunk = 1;
    return ctx.run_step(&batch) < 0 ? 0 : 1;
}

template <class Lookup>
static int check_video_sampler(Ctx& ctx, const std::filesystem::path& fixture, int cap, Lookup buffer,
                               EncodeGeomFn geometry) {
    constexpr int h = 16, w = 32, plane = h * w * 3, original = 7, padded = 9;
    constexpr int latent_frames = 3, patches = latent_frames * (h / 16) * (w / 16);
    constexpr size_t latent_bytes = patches * 4 * 16 * sizeof(uint16_t);
    auto load = [&](const char* name, void* out, size_t bytes) {
        return out && bool(std::ifstream(fixture / name, std::ios::binary).read(static_cast<char*>(out), bytes));
    };
    auto save = [&](const std::string& name, const void* ptr, size_t bytes) {
        return ptr && bool(std::ofstream(fixture / name, std::ios::binary).write(static_cast<const char*>(ptr), bytes));
    };
    std::vector<uint8_t> bytes(original * plane);
    if (!load("source.rgb", bytes.data(), bytes.size())) return 1;
    std::vector<float> pixels(bytes.begin(), bytes.end());
    pixels.resize(padded * plane);
    auto* encoded = buffer("dit.encoded_lq", RAD_BF16, cap * 4, 16, RAD_BUF_PERSIST);
    auto* reflected = buffer("vae.reflected_rgb", RAD_F32, cap * 256, 3, RAD_BUF_PERSIST);
    RadVideoGenBatch clip{};
    clip.enc_pixels = pixels.data();
    clip.enc_width = w;
    clip.enc_height = h;
    clip.n_steps = 1;
    std::array<int32_t, 25> descriptor{};
    clip.enc_geom_d = descriptor.data();
    clip.n_chunks = 1;
    RadBatch batch{};
    batch.vgen_b = &clip;
    batch.gen = RAD_GEN_PASS_VENCODE;
    auto run = [&] { return ctx.run_step(&batch) >= 0 && ctx.quiesce() >= 0; };
    for (int n : {1, 2, 5, original}) {
        clip.geom.frames = n;
        const int64_t shape[] = {n, h, w, 3};
        if (!geometry || geometry(RAD_GEN_PASS_VENCODE, shape, descriptor.data(), descriptor.size()) != 25) return 1;
        clip.enc_frames = descriptor[23];
        std::copy_n(bytes.data(), n * plane, pixels.data());
        for (int i = n; i < clip.enc_frames; ++i)
            std::copy_n(pixels.data() + (n - 1) * plane, plane, pixels.data() + i * plane);
        if (!run()) return 1;
        const int t = 1 + (n + 2) / 4;
        if (descriptor[0] != n || descriptor[24] != t || descriptor[23] != 4 * t - 3) return 1;
        const size_t encoded_bytes = t * (h / 8) * (w / 8) * 16 * sizeof(uint16_t);
        if (!save("encoded-" + std::to_string(n) + ".bf16", encoded, encoded_bytes)) return 1;
        if ((n == 2 || n == original) &&
            !save("pad-" + std::to_string(n) + ".f32", reflected, (4 * t - 3) * plane * sizeof(float))) return 1;
    }
    auto* hidden = buffer("fixture.post_transformer", RAD_BF16, cap, 2560, RAD_BUF_PERSIST);
    auto* projected = buffer("fixture.projected", RAD_BF16, cap, 2560, RAD_BUF_PERSIST);
    auto* noise = buffer("dit.x_t", RAD_BF16, cap * 4, 16, RAD_BUF_PERSIST);
    auto* endpoint = buffer("dit.denoised_latent", RAD_BF16, cap * 4, 16, RAD_BUF_PERSIST);
    auto* velocity = buffer("dit.vid_sample", RAD_BF16, cap * 4, 16, RAD_BUF_TRANSIENT);
    auto* timestep = static_cast<uint16_t*>(buffer("dit.timestep", RAD_BF16, 1, 0, RAD_BUF_PERSIST));
    auto* grid = static_cast<int32_t*>(buffer("dit.latent_grid", RAD_I32, 3, 0, RAD_BUF_PERSIST));
    auto* head_grid = static_cast<int32_t*>(buffer("dit.vid_out.patch_grid", RAD_I32, 3, 0, RAD_BUF_PERSIST));
    constexpr size_t hidden_bytes = patches * 2560 * sizeof(uint16_t);
    if (!noise || !load("post-transformer.bf16", hidden, hidden_bytes)) return 1;
    std::array<uint32_t, 2> seed{519, 0};
    clip.seed = seed.data();
    clip.geom.lat_frames = latent_frames;
    clip.geom.lat_h = h / 8;
    clip.geom.lat_w = w / 8;
    clip.geom.n_text = 5;
    batch.n_tok = patches + clip.geom.n_text;
    batch.gen = RAD_GEN_PASS_VSTEP;
    ++clip.geom.lat_frames;
    if (ctx.run_step(&batch) >= 0) return 1;
    --clip.geom.lat_frames;
    if (!run() || !save("native-noise.bf16", noise, latent_bytes) ||
        !save("native-endpoint.bf16", endpoint, latent_bytes) || !save("native-projected.bf16", projected, hidden_bytes))
        return 1;
    std::array<char, latent_bytes> first;
    std::memcpy(first.data(), noise, latent_bytes);
    if (!run() || std::memcmp(first.data(), noise, latent_bytes)) return 1;
    ++seed[1];
    if (!run() || !std::memcmp(first.data(), noise, latent_bytes)) return 1;
    clip.seed = nullptr;
    if (!load("shared-noise.bf16", noise, latent_bytes) || !run()) return 1;
    if (!timestep || *timestep != rad_f32_to_bf16(1000) ||
        !grid || grid[0] != latent_frames || grid[1] != h / 8 || grid[2] != w / 8 ||
        !head_grid || head_grid[0] != latent_frames || head_grid[1] != h / 16 || head_grid[2] != w / 16) return 1;
    if (!save("velocity.bf16", velocity, latent_bytes) || !save("endpoint.bf16", endpoint, latent_bytes) ||
        !save("projected.bf16", projected, hidden_bytes)) return 1;
    auto* rgb = static_cast<uint8_t*>(buffer("vae.rgb8", RAD_U8, cap * 1024, 3, RAD_BUF_PERSIST));
    auto* decoded = buffer("vae.decoder.rgb", RAD_BF16, cap * 1024, 3, RAD_BUF_TRANSIENT);
    if (!rgb) return 1;
    std::fill_n(rgb, padded * plane, 0xa5);
    batch.gen = RAD_GEN_PASS_VDECODE;
    clip.n_frames_out = original;
    if (!run() || !save("trim.rgb", rgb, original * plane) ||
        !save("decoded.bf16", decoded, padded * plane * sizeof(uint16_t)) ||
        !std::all_of(rgb + original * plane, rgb + padded * plane, [](uint8_t b) { return b == 0xa5; })) return 1;
    clip.n_frames_out = padded;
    if (ctx.run_step(&batch) >= 0) return 1;
    clip.n_frames_out = original;
    clip.chunk = 1;
    clip.n_chunks = 2;
    return ctx.run_step(&batch) < 0 ? 0 : 1;
}

int main(int argc, char** argv) {
    const bool sampler = argc == 5 && std::strcmp(argv[4], "--sampler") == 0;
    const bool head = argc == 5 && std::strcmp(argv[4], "--visual-head") == 0;
    const bool temporal = argc == 5 && std::strcmp(argv[4], "--temporal-upsample") == 0;
    const bool video_decoder = argc == 5 && std::strcmp(argv[4], "--temporal-decoder") == 0;
    const bool video_sampler = argc == 5 && std::strcmp(argv[4], "--temporal-sampler") == 0;
    const bool video_vae = argc == 5 && std::strcmp(argv[4], "--temporal-vae") == 0;
    if (argc != 4 && !video_sampler && !video_vae && !sampler && !head && !temporal && !video_decoder) return 2;
    const std::filesystem::path fixture = argv[3];
    RadDeviceProps props{};
    if (rad_dev_props(0, &props) < 0 || !props.is_host_backend) return 2;
    RadFile model;
    if (model.open(argv[1]) < 0) return 1;
    LoadedPlugins plugins;
    const char* arch = "seedvr2_still_vae";
    if (video_sampler) arch = "seedvr2_temporal_sampler_fixture";
    else if (video_vae) arch = "seedvr2_temporal_vae_fixture";
    else if (video_decoder) arch = "seedvr2_temporal_decoder_fixture";
    else if (temporal) arch = "seedvr2_temporal_upsample_fixture";
    else if (head) arch = "seedvr2_visual_head_fixture";
    else if (sampler) arch = "seedvr2_sampler_fixture";
    if (rad_tools_load_plugins(argv[2], {"ref"}, arch, "", &plugins) < 0) return 1;
    const int h = head ? 32 : 16, w = head ? 48 : 32;
    const int max_patches = h * w / 256 + 1;
    const int latent_capacity = 4 * max_patches, pixel_capacity = 256 * max_patches;
    RadBuildCtx build{};
    const int clip_frames = video_decoder ? 3 : 5, clip_height = 2, clip_width = video_decoder ? 2 : 3;
    const int clip_capacity = clip_frames * clip_height * clip_width;
    build.max_tok = video_sampler ? 18 : video_vae ? 9 : video_decoder ? clip_capacity / 4 : temporal ? clip_capacity : max_patches;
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
    if (video_sampler) return check_video_sampler(ctx, fixture, build.max_tok, buffer, rad_tools_encode_geom(plugins));
    if (video_vae) return check_video_vae(ctx, fixture, build.max_tok, buffer);
    if (temporal || video_decoder) {
        const int input_channels = video_decoder ? 16 : 512, output_channels = video_decoder ? 3 : 512;
        const int spatial_scale = video_decoder ? 8 : 2, temporal_scale = video_decoder ? 4 : 2;
        const int out_capacity = clip_capacity * spatial_scale * spatial_scale * temporal_scale;
        const std::string up_scope = "vae.decoder.up_blocks.0.upsamplers.0";
        const auto output_name = video_decoder ? "vae.decoder.rgb" : up_scope + ".output";
        const auto grid_name = video_decoder ? "vae.decoder.up_blocks.2.upsamplers.0.grid" : up_scope + ".grid";
        auto* input = static_cast<char*>(buffer(video_decoder ? "dit.denoised_latent" : "fixture.up_input",
                RAD_BF16, clip_capacity, input_channels, RAD_BUF_PERSIST));
        auto* output = static_cast<const char*>(buffer(output_name.c_str(), RAD_BF16, out_capacity,
                                                       output_channels, RAD_BUF_TRANSIENT));
        auto* grid = static_cast<const int32_t*>(buffer(grid_name.c_str(), RAD_I32, 3, 0, RAD_BUF_PERSIST));
        auto* rgb = video_decoder ? static_cast<char*>(buffer("vae.rgb8", RAD_U8, out_capacity, 3, RAD_BUF_PERSIST)) : nullptr;
        auto* level_one = video_decoder ? static_cast<const char*>(buffer("fixture.level_one", RAD_BF16,
                    clip_capacity * 64, 512, RAD_BUF_PERSIST)) : nullptr;
        if (!input || !output || !grid || (video_decoder && (!rgb || !level_one))) return 1;
        if (!std::ifstream(fixture / (video_decoder ? "latent.bf16" : "features.bf16"), std::ios::binary)
                .read(input, clip_capacity * input_channels * sizeof(uint16_t))) return 1;
        RadVideoGenBatch clip{};
        clip.n_chunks = 1;
        clip.geom.lat_h = clip_height;
        clip.geom.lat_w = clip_width;
        RadBatch batch{};
        batch.gen = RAD_GEN_PASS_VDECODE;
        batch.vgen_b = &clip;
        for (int frames : {clip_frames, video_decoder ? 2 : 3, 1}) {
            clip.geom.lat_frames = frames;
            if (ctx.run_step(&batch) < 0 || ctx.quiesce() < 0) return 1;
            if (grid[0] != 1 + temporal_scale * (frames - 1) ||
                grid[1] != spatial_scale * clip_height || grid[2] != spatial_scale * clip_width) return 1;
            const size_t elements = grid[0] * grid[1] * grid[2] * output_channels;
            const auto name = (video_decoder ? "decoded-" : "up-") + std::to_string(frames);
            if (!std::ofstream(fixture / (name + ".bf16"), std::ios::binary).write(output, elements * 2)) return 1;
            if (video_decoder) {
                if (!std::ofstream(fixture / (name + ".rgb"), std::ios::binary).write(rgb, elements)) return 1;
                const size_t level_bytes = grid[0] * (grid[1] / 2) * (grid[2] / 2) * 512 * sizeof(uint16_t);
                if (!std::ofstream(fixture / ("level-one-" + std::to_string(frames) + ".bf16"), std::ios::binary)
                        .write(level_one, level_bytes)) return 1;
            }
        }
        if (video_decoder) {
            clip.n_chunks = 2;
            clip.chunk = 1;
            if (ctx.run_step(&batch) >= 0) return 1;
            clip.n_chunks = 1;
            clip.chunk = 0;
        }
        clip.geom.lat_frames = clip_frames + 1;
        return ctx.run_step(&batch) < 0 ? 0 : 1;
    }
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
