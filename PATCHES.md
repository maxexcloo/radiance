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
| `port/engine-seedvr2` | SeedVR2 3B (`seedvr2`), the native engine replacing the original `seedvr2_3b_still`: native rad-convert of the E4M3 checkpoint, standard libgeneric kernels, shared transient buffers, host tests | `port/torch-tensor` | [#1062](https://codeberg.org/StillDeadcode/radiance/pulls/1062), checked on a card |
| `port/seedvr2-colour` | ComfyUI-SeedVR2's default wavelet colour fix on SeedVR2's stills and clips, with the `wavelet_blur` op in libref, libavx and libgeneric | `port/engine-seedvr2` | [#1135](https://codeberg.org/StillDeadcode/radiance/pulls/1135) |
| `port/flashvsr` | FlashVSR+ turbo (`flashvsr`): streamed clip windows with history, block-select and block-sparse attention in libref, libavx and libgeneric, native rad-convert, per-block host parity; `RAD_BUILD_FLASHVSR` | `port/torch-tensor` | [#1100](https://codeberg.org/StillDeadcode/radiance/pulls/1100), checked on a card |
| `port/kandinsky-vsr` | Kandinsky 6.0 Video SR 2.0 (`kandinsky6sr`): native rad-convert with baked PiFlow steps, VSA top-CDF selection, standard ops, host parity on a tiny clip; `RAD_BUILD_KANDINSKY_VSR` | — | [#1101](https://codeberg.org/StillDeadcode/radiance/pulls/1101), checked on a card |
| `port/video-card-steps` | A video model card states `video_fixed_steps`, or `video_default_steps` and `video_max_steps`, as an image card states its steps, so Studio can follow fixed video schedules | — | [#1132](https://codeberg.org/StillDeadcode/radiance/pulls/1132) |
| `port/kandinsky-still` | Kandinsky 6.0 Video SR restores a single frame as a five-frame window | `port/kandinsky-vsr` | [#1136](https://codeberg.org/StillDeadcode/radiance/pulls/1136) |
| `port/filter-gen-kernels` | On-card selftest cases for `gemm_nt_bias`'s filter activations, with LazySaintDaniel's commit (the kernels themselves are in 2.9.0) | — | [#1093](https://codeberg.org/StillDeadcode/radiance/pulls/1093) |
| `port/pool-fit-n` | A pool routes a request by its `n` against each member's `image_max_batch`, and its card states the widest | — | [#1141](https://codeberg.org/StillDeadcode/radiance/pulls/1141) |
| `port/refusal-operands` | A kernel refusing at issue names its operands' dtypes and shapes | — | [#1143](https://codeberg.org/StillDeadcode/radiance/pulls/1143) |

On 2.9.0, upstream holds the former `cold-cards` (#1053), `image-cards` (#1054), `image-refs-context` (#993), `fleet-pool-placement` (#994), `device-hole-bufs` (#1014), the kernels of `filter-gen-kernels` (#1016), `load-progress` (#1058), `restoration` (#1059, #1060), `restoration-video` (#1061), `stream-waits` (#1072), Ideogram 4.6 (#1066) and libr3d's head-256 dense attention (#1071). On 2.8.0 it took `fault-report-reused-va` (#975), `image-response-model` (#976), `fleet-config-check` (#977), `cold-loras` (#979), `operator-metadata` (#980), `image-capacity-error` (#982), `request-priority` (#983) and `job-id-routing` (#986).
