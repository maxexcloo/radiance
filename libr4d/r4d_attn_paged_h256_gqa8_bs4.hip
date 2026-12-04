// Qwen4-35B-A3B's eight queries per KV head use four-token pages for QSA.
#define R4D_ATTN_GQA 8
#define R4D_ATTN_H128 0
#define G8_BLOCK_SIZE 4
#define R4D_ATTN_SYMBOL_TAG 8_bs4
#include "r4d_attn_paged_gqa8.hip"
