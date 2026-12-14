# Patches

`main` mirrors upstream [Radiance](https://codeberg.org/StillDeadcode/radiance). Each patch is one
feature on the upstream release tag, kept as a branch on the Codeberg fork
[`maxexcloo/radiance`](https://codeberg.org/maxexcloo/radiance), and each `port/*` branch is the
head of its upstream PR. `build` merges them in the table's order and publishes the image.

A patch adds a feature Studio or another of our uses needs, as one cleanly delineated change
written to Radiance's own conventions (API shapes, naming, docs and tests) so it can go upstream
unchanged. Standard APIs and upstream's designs come before fork-only ones.

| Branch | Purpose | Needs | Upstream |
|---|---|---|---|
| `port/torch-tensor` | `rad-convert --add` takes torch.save files (`.pt`, `.pth`), and a file that saved one bare tensor reads as that tensor | — | [#1077](https://codeberg.org/StillDeadcode/radiance/pulls/1077) |
| `port/engine-seedvr2` | SeedVR2 3B (`seedvr2`), the native engine replacing the original `seedvr2_3b_still`: native rad-convert of the E4M3 checkpoint, standard libgeneric kernels, shared transient buffers, host tests and reference parity against ComfyUI-SeedVR2 on a tiny model; ComfyUI-SeedVR2's default wavelet colour fix (`wavelet_blur` in libref, libavx and libgeneric) | `port/torch-tensor` | [#1062](https://codeberg.org/StillDeadcode/radiance/pulls/1062), checked on a card |
| `port/flashvsr` | FlashVSR+ turbo (`flashvsr`): streamed clip windows with history, block-select and block-sparse attention in libref, libavx and libgeneric, native rad-convert, per-block host parity | `port/engine-seedvr2` | [#1100](https://codeberg.org/StillDeadcode/radiance/pulls/1100), checked on a card |
| `port/kandinsky-vsr` | Kandinsky 6.0 Video SR 2.0 (`kandinsky6sr`): native rad-convert with baked PiFlow steps, VSA top-CDF selection, standard ops, host parity on a tiny clip; a single frame restores as a five-frame window | — | [#1101](https://codeberg.org/StillDeadcode/radiance/pulls/1101), checked on a card |
| `port/video-card-steps` | A video model card states `video_fixed_steps`, or `video_default_steps` and `video_max_steps`, as an image card states its steps, so Studio can follow fixed video schedules | — | [#1132](https://codeberg.org/StillDeadcode/radiance/pulls/1132) |
| `port/filter-gen-kernels` | On-card selftest cases for `gemm_nt_bias`'s filter activations, with LazySaintDaniel's commit (the kernels themselves are in 2.9.0) | — | [#1093](https://codeberg.org/StillDeadcode/radiance/pulls/1093) |
| `port/pool-fit-n` | A pool routes a request by its `n` against each member's `image_max_batch`, and its card states the widest | — | [#1141](https://codeberg.org/StillDeadcode/radiance/pulls/1141) |
| `port/refusal-operands` | A kernel refusing at issue names its operands' dtypes and shapes | — | [#1143](https://codeberg.org/StillDeadcode/radiance/pulls/1143) |
| `port/load-retry` | A load that gives its room to later loads starts again once its op is idle, instead of staying `loading` with nothing running | — | [#1179](https://codeberg.org/StillDeadcode/radiance/pulls/1179) |
| `port/pool-ref-int` | A pool card states its widest `image_max_ref_images` as an integer | — | [#1180](https://codeberg.org/StillDeadcode/radiance/pulls/1180) |
| `port/load-error-code` | A failed load's refusal names its kind in the error's `code` (`insufficient_memory`, `load_timeout`, `load_failed`, `weights_unavailable`, `unsupported`), and the last two answer 500 without `Retry-After` | — | [#1183](https://codeberg.org/StillDeadcode/radiance/pulls/1183) |
| `port/h3-image` | MiniMax-H3-Image (`minimaxh3image`) in the minimaxh3 plugin: t2i and multi-reference edits, the 6-step PDD schedule with a head a step, the image VAE, the `minimax-h3-image-i8` recipe; H3's LoRAs apply unchanged | — | for [#640](https://codeberg.org/StillDeadcode/radiance/issues/640), PR after a card check |
| `port/zimage` | Z-Image / Turbo (`zimage`): text to image with the Qwen3-4B encoder, the single-stream DiT and FLUX.1's VAE (FLUX.2's decoder block moved to `arch/common`), bf16 and IQ8R recipes, ComfyUI LoRA names | — | [#1218](https://codeberg.org/StillDeadcode/radiance/pulls/1218) |
| `port/load-host-queue` | Host-memory waits are first-come, so two loads that cannot both fit no longer wait each other out until the timeout; the margin applied is logged; an all-reduce allocation out of VRAM at declare is `RAD_E_NOMEM`, which the retry covers; a load whose host memory can never be made free fails at once | `port/load-retry` | [#1242](https://codeberg.org/StillDeadcode/radiance/pulls/1242) |
| `port/load-wait-memory` | A request waits out a load that failed for memory and is retried, instead of an immediate 503 `insufficient_memory` | `port/load-error-code` | [#1249](https://codeberg.org/StillDeadcode/radiance/pulls/1249) |
| `port/card-loras` | A generator card states `max_loras` and `max_lora_rank`; a pool card the widest | — | [#1248](https://codeberg.org/StillDeadcode/radiance/pulls/1248) |
| `port/restoration-caps` | A restoration model's card states `video_upscale` when it restores clips | — | [#1251](https://codeberg.org/StillDeadcode/radiance/pulls/1251) |
| `port/load-cancel` | An unload cancels a load in flight; an admin load whose client left and nothing else wants stops | `port/load-host-queue` | [#1256](https://codeberg.org/StillDeadcode/radiance/pulls/1256) |
| `port/load-spare-busy` | A load nothing waits for never evicts a model with queued or running requests, and gives up cold instead of failing | `port/load-cancel` | [#1263](https://codeberg.org/StillDeadcode/radiance/pulls/1263) |

On 2.9.0, upstream holds the former `cold-cards` (#1053), `image-cards` (#1054), `image-refs-context` (#993), `fleet-pool-placement` (#994), `device-hole-bufs` (#1014), the kernels of `filter-gen-kernels` (#1016), `load-progress` (#1058), `restoration` (#1059, #1060), `restoration-video` (#1061), `stream-waits` (#1072), Ideogram 4.6 (#1066) and libr3d's head-256 dense attention (#1071). On 2.8.0 it took `fault-report-reused-va` (#975), `image-response-model` (#976), `fleet-config-check` (#977), `cold-loras` (#979), `operator-metadata` (#980), `image-capacity-error` (#982), `request-priority` (#983) and `job-id-routing` (#986).
