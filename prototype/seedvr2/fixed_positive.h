// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "block_weights.h"

namespace seedvr2 {
struct FixedPositive {
    static constexpr int text_rows = 58, hidden = 2560;
    rad_buf text, ids;
    rad_weight positive;
    rad_op iota, lookup;

    int declare(RadBuilder* b) {
        using namespace rad::arch;
        text = decl_b(b, "dit.txt_hidden", RAD_BF16, {text_rows, hidden}, RAD_BUF_PERSIST);
        ids = decl_b(b, "dit.text_ids", RAD_I32, {text_rows});
        positive = seedvr2::mapped_weight(b, "dit.positive_hidden", {text_rows, hidden});
        if (!text || !ids || !positive) return RAD_E_INVAL;

        iota = iota_op(b, text_rows, 0, 1, ids);
        lookup = rw(b, RAD_OP(b, "embed_lookup", RAD_PARAMS(RAD_RANGE("M", 1, text_rows),
                      RAD_INT("n_vocab", text_rows), RAD_INT("n_embd", hidden), RAD_STR("dtype", "bf16")),
                      RAD_WEIGHTS(positive)), {ids}, {text});
        if (!iota || !lookup) return RAD_E_NOKERNEL;
        return RAD_OK;
    }

    int load(RadCtx* c) const {
        using namespace rad::arch;
        RAD_ARCH_TRY(RAD_ISSUE_N(c, iota, text_rows, brows(ids, text_rows)));
        return RAD_ISSUE_N(c, lookup, text_rows, brows(ids, text_rows), RAD_W(positive), brows(text, text_rows));
    }
};
} // namespace seedvr2
