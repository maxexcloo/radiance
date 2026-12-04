// SPDX-License-Identifier: Apache-2.0
#include "mmrope.h"

namespace seedvr2_block0_mmrope {
using namespace rad::arch;
using seedvr2::WindowRotaryLayout;

constexpr int text_rows = WindowRotaryLayout::text_rows, table_rows = WindowRotaryLayout::table_rows;
constexpr int hidden = seedvr2::RotaryStream::heads * seedvr2::RotaryStream::lanes;
constexpr int qkv_width = 3 * hidden;

struct Block {
    int64_t capacity;
    rad_weight coefficients;
    rad_buf table, text_ids, routes, packed, cu;
    std::array<rad_buf, 3> positions, text_positions;
    rad_buf destinations, text_cu, attended, restored, pooled;
    rad_op text_iota, pack, attention, scatter, mean;
    seedvr2::RotaryStream visual, text;
    WindowRotaryLayout layout;

    int declare(RadBuilder* b, int64_t max_joint_rows) {
        capacity = max_joint_rows;
        if (capacity <= text_rows || capacity > INT32_MAX) return RAD_E_SHAPE;
        Names names("dit.block0");
        const char* name = names.f("rotary_coefficients");
        RAD_ARCH_TRY(map_copy(b, name, name));
        coefficients = decl_w(b, name, RAD_F32, {table_rows, 42}, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, grp_model());
        table = decl_b(b, names.f("rotary_table"), RAD_F32, {table_rows, 42}, RAD_BUF_PERSIST);
        text_ids = decl_b(b, names.f("text_positions"), RAD_I32, {text_rows});
        if (!coefficients || !table || !text_ids) return RAD_E_INVAL;
        text_iota = iota_op(b, text_rows, 0, 1, text_ids);
        if (!text_iota) return RAD_E_NOKERNEL;
        text_positions.fill(text_ids);
        const int64_t max_visual = capacity - text_rows;
        for (int i = 0; i < 3; ++i) {
            positions[i] = decl_b(b, names.f("window_pos%d", i), RAD_I32, {max_visual}, RAD_BUF_PERSIST);
            if (!positions[i]) return RAD_E_INVAL;
        }
        auto vid = decl_b(b, names.f("window_qkv"), RAD_BF16, {max_visual, qkv_width}, RAD_BUF_PERSIST);
        auto txt = decl_b(b, names.f("txt.qkv"), RAD_BF16, {text_rows, qkv_width}, RAD_BUF_PERSIST);
        RAD_ARCH_TRY(visual.declare(b, "dit.block0.vid", max_visual, vid, table, positions));
        RAD_ARCH_TRY(text.declare(b, "dit.block0.txt", text_rows, txt, table, text_positions));
        routes = decl_b(b, names.f("joint_indices"), RAD_I32, {capacity}, RAD_BUF_PERSIST);
        cu = decl_b(b, names.f("cu_seqlens"), RAD_I32, {1 + capacity / (text_rows + 1)}, RAD_BUF_PERSIST);
        packed = decl_b(b, names.f("joint_qkv"), RAD_BF16, {capacity, qkv_width}, RAD_BUF_PERSIST);
        if (!routes || !cu || !packed) return RAD_E_INVAL;
        pack = rows_op(b, "gather_rows2", capacity, qkv_width, {vid, txt, routes}, {packed});
        destinations = decl_b(b, names.f("output_rows"), RAD_I32, {capacity}, RAD_BUF_PERSIST);
        text_cu = decl_b(b, names.f("text_cu_seqlens"), RAD_I32, {text_rows + 1}, RAD_BUF_PERSIST);
        attended = decl_b(b, names.f("attended"), RAD_BF16, {capacity, hidden});
        restored = decl_b(b, names.f("restored"), RAD_BF16, {capacity, hidden}, RAD_BUF_PERSIST);
        pooled = decl_b(b, names.f("pooled_text"), RAD_BF16, {text_rows, hidden}, RAD_BUF_PERSIST);
        if (!destinations || !text_cu || !attended || !restored || !pooled) return RAD_E_INVAL;
        constexpr int head_dim = seedvr2::RotaryStream::lanes;
        attention = rw(b, RAD_OP(b, "attn_dense", RAD_PARAMS(RAD_RANGE("M", 1, capacity),
                       RAD_INT("head_dim", head_dim), RAD_INT("gqa", 1), RAD_INT("causal", 0),
                       RAD_STR("dtype", "bf16"), RAD_F64("scale", 1.0 / std::sqrt(double(head_dim))),
                       RAD_INT("max_seqlen", std::min<int64_t>(capacity, table_rows * table_rows + text_rows))),
                       RAD_NOWEIGHTS), {packed, cu}, {attended});
        scatter = rows_op(b, "scatter_rows", capacity, hidden, {attended, destinations, restored}, {restored});
        mean = rows_op(b, "seg_mean", capacity, hidden, {restored, text_cu}, {pooled});
        return pack && attention && scatter && mean ? RAD_OK : RAD_E_NOKERNEL;
    }

    int run(RadCtx* c, const seedvr2::StillWindows& windows) {
        if (!layout.set(windows, capacity)) return RAD_E_SHAPE;
        const auto upload = [c](rad_buf dst, const auto& v) {
            return rad_memcpy_async(rad_buf_ptr(c, dst), v.data(), v.size() * sizeof(int32_t), rad_stream(c));
        };
        const void* source = rad_weight_ptr(c, coefficients);
        if (!source) return RAD_E_STATE;
        int status = rad_memcpy_async(rad_buf_ptr(c, table), source, table_rows * 42 * sizeof(float), rad_stream(c));
        if (status < 0) return status;
        for (int i = 0; i < 3; ++i) {
            status = upload(positions[i], layout.visual[i]);
            if (status < 0) return status;
        }
        const int64_t rows = windows.rows.size(), joint = layout.joint.size();
        // Complete the host uploads before another tile can reuse the layout vectors.
        if (upload(routes, layout.joint) < 0 || upload(cu, layout.cu) < 0 ||
            upload(destinations, layout.restore) < 0 || upload(text_cu, layout.text_cu) < 0 ||
            rad_stream_sync(rad_stream(c)) < 0 ||
            RAD_ISSUE_N(c, text_iota, text_rows, brows(text_ids, text_rows)) < 0 ||
            visual.step(c, rows, table, positions) < 0 ||
            text.step(c, text_rows, table, text_positions) < 0) return RAD_E_STATE;
        status = RAD_ISSUE_N(c, pack, joint, brows(visual.qkv, rows), brows(text.qkv, text_rows),
                             brows(routes, joint), brows(packed, joint));
        if (status < 0) return status;
        status = RAD_ISSUE_N(c, attention, joint, bcol(packed, 0, hidden, joint),
                             bcol(packed, hidden, hidden, joint), bcol(packed, 2 * hidden, hidden, joint),
                             brows(cu, layout.cu.size()), brows(attended, joint));
        if (status < 0) return status;
        status = RAD_ISSUE_N(c, scatter, joint, brows(attended, joint), brows(destinations, joint),
                             brows(restored, joint));
        if (status < 0) return status;
        const int64_t repeats = joint - rows;
        return RAD_ISSUE_N(c, mean, repeats, bcol_at(restored, rows, hidden, 0, hidden, repeats),
                           brows(text_cu, text_rows + 1), brows(pooled, text_rows));
    }
};
static Block models[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta*, const RadBuildCtx* ctx) {
    int slot = rad_build_slot(ctx);
    if (ctx->world_size != 1 || ctx->rank || slot < 0 || slot >= RAD_MAX_SLOTS) return RAD_E_INVAL;
    return models[slot].declare(b, ctx->max_tok);
}

static void step(RadCtx* c, const RadBatch* batch) {
    auto& block = models[rad_slot(c)];
    const auto* tile = batch->gen_b;
    if (batch->gen != RAD_GEN_PASS_DENOISE || !tile || tile->dec_height < 1 || tile->dec_width < 1 ||
        tile->dec_height % 16 || tile->dec_width % 16 || batch->n_tok > block.capacity - text_rows ||
        int64_t(tile->dec_height / 16) * (tile->dec_width / 16) != batch->n_tok) {
        rad_step_fail(c, "SeedVR2 MM-RoPE requires an aligned still within joint row capacity");
        return;
    }
    // Block zero is regular. The isolated fixture also exercises the clipped odd-block layout.
#ifdef SEEDVR2_TEST_SHIFTED
    constexpr bool shifted = true;
#else
    constexpr bool shifted = false;
#endif
    if (block.run(c, seedvr2::still_windows(tile->dec_height / 16, tile->dec_width / 16, shifted)) < 0)
        rad_step_fail(c, "SeedVR2 window attention failed");
}
} // namespace seedvr2_block0_mmrope

RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(seedvr2_block0_mmrope, "seedvr2_3b_block0_mmrope", "", "0.1", "SeedVR2 block-zero window attention")
