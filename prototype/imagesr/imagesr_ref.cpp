// SPDX-License-Identifier: Apache-2.0
#include <rad_abi_layout.h>
#include <rad_plugin.h>

#include <cmath>

namespace {
int64_t integer(const RadArgs* a, const char* name) {
    long long value{};
    rad_args_geti(a, name, &value);
    return value;
}

double scalar(const RadArgs* a, const char* name) {
    for (int i = 0; i < a->n_p; ++i)
        if (a->p[i].kind == RAD_P_F64 && !strcmp(a->p[i].key, name)) return a->p[i].dval;
    return 0.0;
}

float load(const RadTensor& tensor, int64_t i) {
    const auto* values = static_cast<const uint16_t*>(tensor.data);
    return rad_bf16_to_f32(values[i]);
}

float round_bf16(float value) {
    return rad_bf16_to_f32(rad_f32_to_bf16(value));
}

void store(const RadTensor& tensor, int64_t i, float value) {
    static_cast<uint16_t*>(tensor.data)[i] = rad_f32_to_bf16(value);
}

int64_t voxel(int64_t row, int64_t sub, int64_t side) {
    return (2 * (row / side) + sub / 2) * (2 * side) + 2 * (row % side) + sub % 2;
}

int pack(const RadArgs* a, RadStream) {
    const RadTensor& x = a->t[0];
    const RadTensor& y = a->t[1];
    const auto c = integer(a, "c"), side = integer(a, "side");
    const float scale = scalar(a, "scale");
    for (int64_t row = 0; row < y.shape[0]; ++row)
        for (int64_t sub = 0; sub < 4; ++sub)
            for (int64_t ch = 0; ch < c; ++ch)
                store(y, row * 4 * c + sub * c + ch, load(x, voxel(row, sub, side) * c + ch) * scale);
    return RAD_OK;
}

int correct(const RadArgs* a, RadStream) {
    const RadTensor& x = a->t[0];
    const RadTensor& prediction = a->t[1];
    const RadTensor& y = a->t[2];
    const auto c = integer(a, "c"), side = integer(a, "side");
    const float scale = scalar(a, "scale"), timestep = scalar(a, "t");
    for (int64_t row = 0; row < prediction.shape[0]; ++row)
        for (int64_t sub = 0; sub < 4; ++sub)
            for (int64_t ch = 0; ch < c; ++ch) {
                const auto i = voxel(row, sub, side) * c + ch;
                const float estimate = load(prediction, row * 4 * c + ch * 4 + sub);
                const float corrected = load(x, i) * scale - timestep * estimate;
                store(y, i, corrected / scale);
            }
    return RAD_OK;
}

int ada_norm(const RadArgs* a, RadStream) {
    const RadTensor& x = a->t[0];
    const RadTensor& table = a->t[1];
    const RadTensor& y = a->t[2];
    const auto width = integer(a, "n"), index = integer(a, "index");
    for (int64_t row = 0; row < x.shape[0]; ++row) {
        const auto base = row * width;
        float sum = 0.0f;
        for (int64_t i = 0; i < width; ++i) sum += load(x, base + i);
        const float mean = sum / width;
        float var = 0.0f;
        for (int64_t i = 0; i < width; ++i) {
            const float centered = load(x, base + i) - mean;
            var += centered * centered;
        }
        const float rstd = 1.0f / std::sqrt(var / width + 1e-5f);
        for (int64_t i = 0; i < width; ++i) {
            const float norm = (load(x, base + i) - mean) * rstd;
            const float scale = 1.0f + load(table, (index + 1) * width + i);
            store(y, base + i, norm * scale + load(table, index * width + i));
        }
    }
    return RAD_OK;
}

int residual(const RadArgs* a, RadStream) {
    const RadTensor& update = a->t[0];
    const RadTensor& table = a->t[1];
    const RadTensor& bias = a->t[2];
    const RadTensor& x = a->t[3];
    const auto width = integer(a, "n"), index = integer(a, "index");
    const float* baked_bias = static_cast<const float*>(bias.data);
    for (int64_t row = 0; row < x.shape[0]; ++row)
        for (int64_t i = 0; i < width; ++i) {
            const auto at = row * width + i;
            const float updated = load(x, at) + load(table, index * width + i) * load(update, at);
            store(x, at, baked_bias ? round_bf16(updated) + baked_bias[i] : updated);
        }
    return RAD_OK;
}

static void rotate(const RadTensor& x, const RadTensor& gamma, int64_t heads, int64_t side) {
    constexpr int64_t width = 128;
    float frequencies[24];
    for (int64_t i = 0; i < 24; ++i) frequencies[i] = std::exp(-std::log(10000.0f) * i / 24);
    for (int64_t row = 0; row < x.shape[0]; ++row) {
        for (int64_t head = 0; head < heads; ++head) {
            const int64_t base = (row * heads + head) * width;
            float squares = 0.0f;
            for (int64_t i = 0; i < width; ++i) {
                const float v = load(x, base + i);
                squares += v * v;
            }
            const float rstd = 1.0f / std::sqrt(squares / width + 0x1p-23f);
            for (int64_t i = 0; i < width; i += 2) {
                float angle = 0.0f;
                if (i >= 80) angle = (row % side) * frequencies[(i - 80) / 2];
                else if (i >= 32) angle = (row / side) * frequencies[(i - 32) / 2];
                const float cosine = std::cos(angle), sine = std::sin(angle);
                const float x0 = round_bf16(load(x, base + i) * rstd * load(gamma, i));
                const float x1 = round_bf16(load(x, base + i + 1) * rstd * load(gamma, i + 1));
                store(x, base + i, cosine * x0 - sine * x1);
                store(x, base + i + 1, sine * x0 + cosine * x1);
            }
        }
    }
}

int qk(const RadArgs* a, RadStream) {
    const RadTensor& q = a->t[0];
    const RadTensor& k = a->t[1];
    const RadTensor& qw = a->t[2];
    const RadTensor& kw = a->t[3];
    const auto heads = integer(a, "heads"), side = integer(a, "side");
    rotate(q, qw, heads, side);
    rotate(k, kw, heads, side);
    return RAD_OK;
}

constexpr RadParamSpec p_layout[] = {
    {"M", RAD_P_INT, RAD_REQUIRED}, {"c", RAD_P_INT, RAD_REQUIRED},
    {"side", RAD_P_INT, RAD_REQUIRED}, {"scale", RAD_P_F64, RAD_REQUIRED},
    {"t", RAD_P_F64, RAD_OPTIONAL},
};
constexpr RadParamSpec p_mod[] = {
    {"M", RAD_P_INT, RAD_REQUIRED}, {"n", RAD_P_INT, RAD_REQUIRED}, {"index", RAD_P_INT, RAD_REQUIRED},
};
constexpr RadParamSpec p_qk[] = {
    {"M", RAD_P_INT, RAD_REQUIRED}, {"head_dim", RAD_P_INT, RAD_REQUIRED},
    {"heads", RAD_P_INT, RAD_REQUIRED}, {"side", RAD_P_INT, RAD_REQUIRED},
};
constexpr RadOperandSpec o_pack[] = {{"mode", RAD_OPD_IN}, {"packed", RAD_OPD_OUT}};
constexpr RadOperandSpec o_correct[] = {{"mode", RAD_OPD_IN}, {"prediction", RAD_OPD_IN}, {"latent", RAD_OPD_OUT}};
constexpr RadOperandSpec o_norm[] = {{"x", RAD_OPD_IN}, {"modulation", RAD_OPD_WEIGHT}, {"y", RAD_OPD_OUT}};
constexpr RadOperandSpec o_res[] = {
    {"update", RAD_OPD_IN}, {"modulation", RAD_OPD_WEIGHT},
    {"cross_bias", RAD_OPD_WEIGHT, 1}, {"x", RAD_OPD_INOUT},
};
constexpr RadOperandSpec o_qk[] = {
    {"q", RAD_OPD_INOUT}, {"k", RAD_OPD_INOUT}, {"q_gain", RAD_OPD_WEIGHT}, {"k_gain", RAD_OPD_WEIGHT},
};

#define ARRAY(a) a, int(sizeof(a) / sizeof((a)[0]))
constexpr RadOpSchema schemas[] = {
    {"imagesr_pack", ARRAY(p_layout), ARRAY(o_pack), "Scale VAE mode and patchify in pixel-major order"},
    {"imagesr_correct", ARRAY(p_layout), ARRAY(o_correct), "Unpack channel-major prediction and correct the source latent"},
    {"imagesr_ada_norm", ARRAY(p_mod), ARRAY(o_norm), "FP32 affine layer norm with one BF16 output rounding"},
    {"imagesr_residual", ARRAY(p_mod), ARRAY(o_res), "FP32 gated residual and optional precomputed cross-attention bias"},
    {"imagesr_qk", ARRAY(p_qk), ARRAY(o_qk), "Per-head RMSNorm and visual RoPE at the two checkpoint rounding boundaries"},
};
#undef ARRAY
constexpr RadLaunchFn launches[] = {pack, correct, ada_norm, residual, qk};
constexpr RadKernelInfo row(int i) {
    return {
        .name = schemas[i].op, .op = schemas[i].op, .family = "imagesr", .computes = schemas[i].doc,
        .shape = "one tile", .dtypes = "BF16 with optional FP32 bias",
        .domain = RAD_DOMAIN_HOST, .launch = launches[i],
    };
}
constexpr RadKernelInfo rows[] = {row(0), row(1), row(2), row(3), row(4)};
} // namespace

extern "C" uint32_t rad_plugin_abi_version() { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info() {
    static constexpr RadPluginInfo info{RAD_PLUGIN_KERNEL, "imagesr_ref", "0.1", "ImageSR host fit reference", ""};
    return &info;
}
extern "C" int rad_kernel_schema_count() { return 5; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) { return i >= 0 && i < 5 ? &schemas[i] : nullptr; }
extern "C" int rad_kernel_count() { return 5; }
extern "C" const RadKernelInfo* rad_kernel_at(int i) { return i >= 0 && i < 5 ? &rows[i] : nullptr; }

extern "C" int imagesr_ref_custom_op(const char* op, const RadArgs* args) {
    for (int i = 0; i < 5; ++i)
        if (!strcmp(schemas[i].op, op)) return launches[i](args, nullptr);
    return RAD_E_UNSUPPORTED;
}
