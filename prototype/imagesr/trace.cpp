// SPDX-License-Identifier: Apache-2.0
// Observe declared and issued operands without an HTTP driver or GPU.
#include <rad_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

struct RadBuilder { unsigned buffers{}, weights{}, ops{}; int64_t layers{}; };
struct RadCtx {};

static uint16_t source[1024 * 1024 * 3];
static int32_t bounds[2];
static bool explicit_passes;

extern "C" long long rad_meta_geti(const RadModelMeta* meta, const char* name, long long fallback) {
    const auto& b = *reinterpret_cast<const RadBuilder*>(meta);
    if (!std::strcmp(name, "imagesr.vae_only")) return b.layers == 0;
    if (!std::strcmp(name, "transformer.num_visual_blocks")) return b.layers;
    if (!std::strcmp(name, "transformer.imagesr_timestep_row_x1")) return 6;
    if (!std::strcmp(name, "transformer.imagesr_timestep_row_x2")) return 12;
    if (!std::strcmp(name, "transformer.imagesr_timestep_row_x4")) return 19;
    return fallback;
}

extern "C" double rad_meta_getf(const RadModelMeta*, const char* name, double fallback) {
    if (!std::strcmp(name, "transformer.imagesr_timestep_x1")) return 0.05;
    if (!std::strcmp(name, "transformer.imagesr_timestep_x2")) return 0.15;
    if (!std::strcmp(name, "transformer.imagesr_timestep_x4")) return 0.244;
    return fallback;
}

extern "C" rad_buf rad_decl_buffer(RadBuilder* b, const char* name, const RadBufDecl* d) {
    const auto id = ++b->buffers;
    std::printf("buffer\t%u\t%s\t%s", id, name, rad_dtype_name(d->dtype));
    for (unsigned i = 0; i < d->rank; ++i) std::printf("\t%lld", (long long)d->shape[i]);
    std::puts("");
    return id;
}

extern "C" rad_weight rad_decl_weight(RadBuilder* b, const char* name, const RadWeightDecl* d) {
    const auto id = ++b->weights;
    std::printf("weight\t%u\t%s\t%s", id, name, rad_dtype_name(d->dtype));
    for (unsigned i = 0; i < d->rank; ++i) std::printf("\t%lld", (long long)d->shape[i]);
    std::puts("");
    return id;
}

extern "C" int rad_decl_name_map(RadBuilder*, const RadNameMap* m) {
    if (m->n_src != 1) std::abort();
    if (explicit_passes && m->mode != RAD_MAP_COPY) std::abort();
    std::printf("map\t%s\t%s\t%d\t%lld\n", m->declared, m->src[0], m->src_index[0], (long long)m->src_rows[0]);
    return RAD_OK;
}

extern "C" int rad_op_reads(RadBuilder*, rad_op, const rad_buf*, int) { return RAD_OK; }
extern "C" int rad_op_writes(RadBuilder*, rad_op, const rad_buf*, int) { return RAD_OK; }
extern "C" int rad_declare_generator(RadBuilder*, const RadGeneratorDecl*) { return RAD_OK; }
extern "C" int rad_declare_restoration(RadBuilder*, const RadRestorationDecl*) { return RAD_OK; }
extern "C" int rad_slot(RadCtx*) { return 0; }

extern "C" void* rad_buf_ptr(RadCtx*, rad_buf id) {
    return reinterpret_cast<void*>(static_cast<uintptr_t>(id));
}

extern "C" RadStream rad_stream(RadCtx*) { return nullptr; }

extern "C" int rad_memcpy_async(void* dst, const void* src, int64_t bytes, RadStream) {
    std::printf("upload\t%lu\t", (unsigned long)reinterpret_cast<uintptr_t>(dst));
    for (int64_t i = 0; i < bytes; ++i)
        std::printf("%02x", static_cast<const unsigned char*>(src)[i]);
    std::puts("");
    return RAD_OK;
}

extern "C" int rad_step_fail(RadCtx*, const char* error) {
    std::fprintf(stderr, "%s\n", error);
    std::exit(1);
}

extern "C" rad_op rad_decl_op(RadBuilder* b, const char* name, const RadParam* p, int count,
                              const rad_weight*, int) {
    const auto id = ++b->ops;
    std::printf("op\t%u\t%s", id, name);
    for (int i = 0; i < count; ++i) {
        if (p[i].kind == RAD_P_STR) std::printf("\t%s=%s", p[i].key, p[i].sval);
        else if (explicit_passes && p[i].kind == RAD_P_RANGE)
            std::printf("\t%s=%lld..%lld", p[i].key, p[i].ival, p[i].ihi);
        else if (p[i].kind == RAD_P_F64) std::printf("\t%s=%.17g", p[i].key, p[i].dval);
        else std::printf("\t%s=%lld", p[i].key, p[i].ival);
    }
    std::puts("");
    return id;
}

extern "C" int rad_issue(RadCtx*, rad_op op, const RadOperand* operands, int count, int64_t rows) {
    std::printf("issue\t%u\t%lld", op, (long long)rows);
    for (int i = 0; i < count; ++i) {
        const auto& o = operands[i];
        char kind = '?';
        uintptr_t key = o.handle;
        switch (o.kind) {
        case RAD_OPK_NONE: kind = 'n'; break;
        case RAD_OPK_WEIGHT: kind = 'w'; break;
        case RAD_OPK_BUF: kind = 'b'; break;
        case RAD_OPK_RAW:
            if (o.raw == source) { kind = 'p'; key = 0; }
            else if (o.raw == bounds || o.raw == bounds + 1) { kind = 'c'; key = o.raw == bounds + 1; }
            else { kind = explicit_passes ? 'v' : 'b'; key = reinterpret_cast<uintptr_t>(o.raw); }
            break;
        default: std::abort();
        }
        std::printf("\t%c,%lu,%lld,%lld,%lld", kind, (unsigned long)key, (long long)o.offset,
                    (long long)o.rows, (long long)o.cols);
    }
    std::puts("");
    return RAD_OK;
}

int main(int argc, char** argv) {
    const bool project_encoded = argc > 2 && !std::strcmp(argv[2], "--encode-denoise");
    const bool encode = project_encoded || (argc > 2 && !std::strcmp(argv[2], "--encode"));
    const bool decode = argc > 2 && !std::strcmp(argv[2], "--decode");
    const bool video_step = argc > 2 && !std::strcmp(argv[2], "--vstep");
    explicit_passes = video_step || encode || decode || (argc > 2 && !std::strcmp(argv[2], "--denoise"));
    if (explicit_passes ? argc != (video_step ? 9 : 7) : (argc != 5 && argc != 6)) return 2;
    void* plugin = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!plugin) { std::fprintf(stderr, "%s\n", dlerror()); return 1; }
    auto declare = reinterpret_cast<decltype(&rad_arch_declare)>(dlsym(plugin, "rad_arch_declare"));
    auto step = reinterpret_cast<decltype(&rad_arch_step)>(dlsym(plugin, "rad_arch_step"));
    auto version = reinterpret_cast<uint32_t (*)()>(dlsym(plugin, "rad_plugin_abi_version"));
    if (!declare || !step || !version || version() != RAD_ABI_VERSION) return 1;
    RadBuilder builder;
    builder.layers = std::atoi(argv[2]);
    RadBuildCtx build{};
    if (explicit_passes) {
        build.max_tok = std::atoi(argv[3]);
        build.world_size = 1;
    }
    RadModelMeta meta{};
    if (declare(&builder, explicit_passes ? &meta : reinterpret_cast<const RadModelMeta*>(&builder),
                &build) != RAD_OK) return 1;
    RadGenBatch tile{};
    RadBatch batch{};
    RadCtx ctx{};
    if (video_step) {
        RadVideoGenBatch clip{};
        clip.geom.lat_frames = std::atoi(argv[5]);
        clip.geom.lat_h = std::atoi(argv[6]);
        clip.geom.lat_w = std::atoi(argv[7]);
        clip.geom.n_text = std::atoi(argv[8]);
        clip.n_steps = 1;
        batch.gen = RAD_GEN_PASS_VSTEP;
        batch.n_tok = std::atoi(argv[4]) + clip.geom.n_text;
        batch.vgen_b = &clip;
        step(&ctx, &batch);
        return 0;
    }
    if (explicit_passes) {
        batch.gen = encode ? RAD_GEN_PASS_COND : decode ? RAD_GEN_PASS_DECODE : RAD_GEN_PASS_DENOISE;
        batch.n_tok = std::atoi(argv[4]);
        tile.dec_height = std::atoi(argv[5]);
        tile.dec_width = std::atoi(argv[6]);
        int32_t geometry[] = {0, tile.dec_height, tile.dec_width};
        if (encode) {
            tile.n_px = 1;
            tile.px = source;
            tile.px_h = geometry;
        }
        batch.gen_b = &tile;
        step(&ctx, &batch);
        if (project_encoded) {
            batch.gen = RAD_GEN_PASS_DENOISE;
            step(&ctx, &batch);
        }
        return 0;
    }
    const auto h = std::atoi(argv[3]), w = std::atoi(argv[4]);
    int32_t geometry[] = {0, h, w};
    tile.n_px = 1;
    tile.px = source;
    tile.px_h = geometry;
    tile.px_cu = bounds;
    tile.img_cu = bounds;
    tile.dec_height = h;
    tile.dec_width = w;
    int32_t factor = argc == 6 ? std::atoi(argv[5]) : 1;
    batch.n_plugin_words = 1;
    batch.plugin_words_h = &factor;
    batch.gen_b = &tile;
    batch.cu_seqlens = bounds;
    batch.gen = RAD_GEN_PASS_COND;
    std::puts("pass\tencode");
    step(&ctx, &batch);
    if (builder.layers) {
        batch.gen = RAD_GEN_PASS_DENOISE;
        std::puts("pass\tdenoise");
        step(&ctx, &batch);
    }
    batch.gen = RAD_GEN_PASS_DECODE;
    std::puts("pass\tdecode");
    step(&ctx, &batch);
}
