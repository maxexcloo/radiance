// Host replay of the pinned Turbo model on resized RGB24 with saved BF16 scheduler noise.
// The prompt is the released [512,4096] tensor, dumped contiguous in BF16.
#include "plugin_loader.h"
#include "flashvsr_turbo_trace.h"
#include "../core/format/torch_zip.h"
#include "../core/gen/flashvsr_turbo_decoder.h"
#include "../core/gen/flashvsr_turbo_lq.h"
#include "../core/gen/flashvsr_turbo_output.h"
#include "../core/gen/flashvsr_turbo_stack.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <unistd.h>

using namespace flashvsr;

namespace {
TurboDecoderWeights bind_decoder(const rad::TorchZipFile& file, std::vector<std::vector<uint16_t>>& storage) {
    auto tensor = [&](const std::string& name, std::initializer_list<int64_t> shape) -> TurboBF16 {
        const auto& ts = file.tensors();
        const auto it = std::ranges::find(ts, name, &rad::TorchTensor::name);
        if (it == ts.end() || it->dtype != RAD_F32 || !std::ranges::equal(it->shape, shape))
            throw std::runtime_error("invalid decoder tensor " + name);
        auto& data = storage.emplace_back(it->bytes / 4);
        for (std::size_t i = 0; i < data.size(); ++i) {
            float x;
            std::memcpy(&x, it->data + 4 * i, 4);
            data[i] = rad_f32_to_bf16(x);
        }
        return data;
    };
    auto conv = [&](const std::string& key, int in, int out) {
        return TurboProjection{tensor(key + ".weight", {out,in,3,3}), tensor(key + ".bias", {out})};
    };
    TurboDecoderWeights w;
    w.stem = {conv("decoder.1", 784, 512), tensor("decoder.3.weight", {512,512,3,3})};
    for (int g = 0; g < 3; ++g) {
        const int c = 512 >> g;
        for (int l = 0; l < 3; ++l)
            for (int j = 0; j < 3; ++j) {
                const auto key = "decoder." + std::to_string(5 + 6*g + l) + ".conv." + std::to_string(2*j);
                w.groups[g][l][j] = conv(key, j == 0 ? 2*c : c, c);
            }
        w.grow[g] = tensor("decoder." + std::to_string(9 + 6*g) + ".conv.weight", {g ? 2*c : c,c,1,1});
        w.project[g] = tensor("decoder." + std::to_string(10 + 6*g) + ".weight", {g ? 128 : 256,c,3,3});
    }
    w.deepen = tensor("decoder.24.weight", {128,128,3,3});
    w.rgb = conv("decoder.26", 128, 3);
    return w;
}

TurboHostKernels block_kernels(KernelPlugin& plugin) {
    auto op = [&](const char* key) { return plugin.row_or_throw(key)->launch; };
    return TurboHostKernels{op("ref_gemm_nt_bias"),op("ref_rmsnorm_p"),op("ref_ln_mod"),op("ref_gate_add"),
                               op("ref_layernorm"),op("ref_attn_cross")};
}

int replay_block10(char** argv) {
    const std::filesystem::path trace = argv[3];
    auto read = [](const std::filesystem::path& path, std::size_t count) {
        std::vector<uint16_t> data(count);
        if (std::filesystem::file_size(path) != 2 * count ||
            !std::ifstream(path, std::ios::binary).read(reinterpret_cast<char*>(data.data()), 2 * count))
            throw std::runtime_error("invalid BF16 tensor " + path.string());
        return data;
    };
    rad::SafeTensorsFile dit;
    if (dit.open(argv[2]) != RAD_OK) throw std::runtime_error("opening DiT checkpoint");
    KernelPlugin plugin;
    plugin.open_named_or_throw("libref", false);
    TurboCondition condition;
    condition.modulation = read(argv[4], 6 * turbo_width);
    condition.text = read(argv[5], 512 * turbo_width);
    TurboBlockStack block(8, 8, 1, 10);
    auto input = read(trace / "blocks.9.bf16", 4 * 8 * 8 * turbo_width);
    const auto out = block.chunk(block_kernels(plugin), dit, std::move(input), condition);
    compare_turbo_boundary(trace, "blocks.10", out, 0.01);
    return 0;
}

int replay(char** argv, bool compare, bool capture) {
    double limit = 0;
    if (compare) {
        std::size_t used;
        limit = std::stod(argv[9], &used);
        if (used != std::strlen(argv[9]) || !std::isfinite(limit) || limit < 0)
            throw std::invalid_argument("expected a finite nonnegative relative L2 limit");
    }
    const std::filesystem::path dir = argv[1];
    const int width = std::stoi(argv[5]), height = std::stoi(argv[6]);
    int64_t rows;
    if (width % 128 || height % 128 || !rad_wan_dit::grid_rows(4, height/16, width/16, rows))
        throw std::invalid_argument("expected supported positive RGB dimensions divisible by 128");
    const std::size_t pixels = std::size_t(height)*width, bytes = pixels*3;
    const auto rgb_bytes = std::filesystem::file_size(argv[3]), source_frames = rgb_bytes / bytes;
    if (!source_frames || rgb_bytes % bytes) throw std::invalid_argument("invalid RGB24 input length");
    const auto latent_frames = (source_frames - 1) / 4 + 1;
    const auto frames = (latent_frames - 1) * 4 + 1;
    const auto chunks = (latent_frames + 3) / 4;
    const std::size_t noise_elements = 16*4*(pixels/64);
    if (std::filesystem::file_size(argv[4]) != chunks * noise_elements * sizeof(uint16_t) ||
        std::filesystem::file_size(argv[2]) != 512*4096*2)
        throw std::invalid_argument("unexpected prompt or noise file size");
    rad::SafeTensorsFile dit, lq;
    if (dit.open((dir/"dit.safetensors").string()) != RAD_OK || lq.open((dir/"lq_proj_in.safetensors").string()) != RAD_OK)
        throw std::runtime_error("opening Turbo DiT or LQ checkpoint");
    std::string why;
    rad::TorchZipFile tiny;
    if (!compare && !capture && tiny.open((dir/"TCDecoder.ckpt").string(), &why) != RAD_OK) throw std::runtime_error(why);
    KernelPlugin plugin;
    plugin.open_named_or_throw("libref", false);
    auto op = [&](const char* key) { return plugin.row_or_throw(key)->launch; };
    const auto ops = block_kernels(plugin);
    TurboCondition condition;
    {
        TurboSafeWeights s(dit);
        std::vector<uint16_t> prompt(512*4096);
        if (!std::ifstream(argv[2], std::ios::binary).read(reinterpret_cast<char*>(prompt.data()), prompt.size()*2))
            throw std::runtime_error("reading prompt");
        condition = turbo_condition(ops.gemm_nt_bias, op("ref_silu"), {
            s.linear("time_embedding.0",1536,256), s.linear("time_embedding.2",1536,1536),
            s.linear("time_projection.1",9216,1536), s.linear("text_embedding.0",1536,4096),
            s.linear("text_embedding.2",1536,1536)}, prompt);
    }
    TurboSafeWeights d(dit), q(lq);
    const TurboProjection patch{d.tensor("patch_embedding.weight",{1536,16,1,2,2}), d.tensor("patch_embedding.bias",{1536})};
    const TurboHeadWeights head{d.linear("head.proj",64,1536), d.tensor("head.modulation",{1,2,1536})};
    const TurboLQWeights lq_weights{
        {q.tensor("conv1.weight",{2048,768,4,3,3}),q.tensor("conv1.bias",{2048})},
        {q.tensor("conv2.weight",{3072,2048,4,3,3}),q.tensor("conv2.bias",{3072})},
        q.linear("linear_layers.0",1536,3072), q.tensor("norm1.weight",{2048,1,1,1}),q.tensor("norm2.weight",{3072,1,1,1})};
    std::vector<std::vector<uint16_t>> decoder_storage;
    TurboDecoderWeights decoder_weights;
    if (!compare && !capture) decoder_weights = bind_decoder(tiny, decoder_storage);
    TurboLQProjection projection(height,width);
    TurboBlockStack stack(height/16,width/16,30);
    TurboTinyDecoder decoder(height/8,width/8);
    std::ifstream rgb(argv[3], std::ios::binary), rng(argv[4], std::ios::binary);
    auto window = [&](uint64_t start, int count) {
        std::vector<uint8_t> result(bytes*count);
        for (int i = 0; i < count; ++i) {
            rgb.seekg(std::min<uint64_t>(start+i,frames-1)*bytes);
            if (!rgb.read(reinterpret_cast<char*>(result.data()+i*bytes), bytes)) throw std::runtime_error("reading RGB input");
        }
        return result;
    };
    std::vector<uint16_t> noise(noise_elements);
    auto denoise = [&](uint64_t i) {
        if (!rng.read(reinterpret_cast<char*>(noise.data()), noise.size() * 2)) throw std::runtime_error("reading noise");
        auto tokens = projection.block0_input(ops.gemm_nt_bias, op("ref_l2norm_chan"), lq_weights, patch, noise,
            window(i ? 16*i+1 : 0, i ? 16 : 17), [&](int t, TurboBF16 x) {
                if (compare) compare_turbo_boundary(argv[8], "lq." + std::to_string(t), x, limit);
            });
        if (compare) compare_turbo_boundary(argv[8], "conditioned", tokens, limit);
        tokens = stack.chunk(ops, dit, std::move(tokens), condition, [&](int layer, TurboBF16 x) {
            if (compare) compare_turbo_boundary(argv[8], "blocks." + std::to_string(layer), x, limit);
        });
        auto z = turbo_velocity(ops.ln_mod, ops.gemm_nt_bias, head, condition.time_embedding, tokens, height/16, width/16);
        turbo_latent_step(noise, z);
        return z;
    };
    if (compare) {
        compare_turbo_boundary(argv[8], "latent", denoise(0), limit);
        return 0;
    }
    // Publish only complete frames from a successful clip; a retry cannot overwrite an input.
    const std::filesystem::path destination(argv[capture ? 8 : 7]);
    if (std::filesystem::exists(destination)) throw std::runtime_error("RGB output already exists");
    struct Temp {
        std::string path;
        ~Temp() { ::unlink(path.c_str()); }
    };
    std::string pattern = destination.string() + ".XXXXXX";
    const int fd = ::mkstemp(pattern.data());
    if (fd < 0) throw std::runtime_error("creating temporary RGB output");
    Temp temp{pattern};
    std::FILE* file = ::fdopen(fd, "wb");
    if (!file) { ::close(fd); throw std::runtime_error("opening temporary RGB output"); }
    std::unique_ptr<std::FILE, decltype(&std::fclose)> out(file, std::fclose);
    std::vector<uint8_t> frame(bytes);
    for (uint64_t i = 0; i < chunks; ++i) {
        auto z = denoise(i);
        if (capture) {
            if (std::fwrite(z.data(), sizeof(uint16_t), z.size(), out.get()) != z.size())
                throw std::runtime_error("writing first updated latent");
            break;
        }
        const int count = i ? 16 : 13;
        const uint64_t start = i ? 16*i-3 : 0;
        auto video = decoder.chunk(op("ref_conv2d_nhwc"),decoder_weights,4,z,window(start,count));
        for (int t = 0; t < count && start+t < frames; ++t) {
            for (std::size_t p = 0; p < pixels; ++p)
                for (int c = 0; c < 3; ++c) {
                    const float v = rad_bf16_to_f32(video[(c*count+t)*pixels+p]);
                    if (!std::isfinite(v)) throw std::runtime_error("non-finite decoder output");
                    frame[3*p+c] = uint8_t(std::nearbyint(255.f * std::clamp((v+1.f)*.5f,0.f,1.f)));
                }
            if (std::fwrite(frame.data(),1,bytes,out.get()) != bytes) throw std::runtime_error("writing RGB output");
        }
    }
    if (std::fclose(out.release()) != 0) throw std::runtime_error("closing RGB output");
    std::filesystem::create_hard_link(temp.path, destination);
    return 0;
}
}

int main(int argc, char** argv) {
    const bool compare = argc == 10 && std::string_view(argv[7]) == "--compare";
    const bool capture = argc == 9 && std::string_view(argv[7]) == "--first-latent";
    const bool single = argc == 6 && std::string_view(argv[1]) == "--block10";
    if (argc != 8 && !compare && !capture && !single) {
        std::cerr << "usage: flashvsr_turbo_replay MODEL_DIR PROMPT.bf16 INPUT.rgb NOISE.bf16 WIDTH HEIGHT (OUTPUT.rgb | --first-latent OUTPUT.bf16 | --compare REFERENCE_DIR RELATIVE_L2_LIMIT)\n"
                     "       flashvsr_turbo_replay --block10 DIT TRACE_DIR MODULATION.bf16 TEXT.bf16\n";
        return 2;
    }
    try { return single ? replay_block10(argv) : replay(argv, compare, capture); }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
