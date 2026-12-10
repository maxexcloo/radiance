# Patches

`main` mirrors upstream [Radiance](https://codeberg.org/StillDeadcode/radiance). Each `patch/*`
branch is one feature based on the upstream release tag; `build` merges them in this order and
publishes the image. Upstream status is the owner's decision once a patch is proven.

A patch adds a feature Studio or another of our uses needs, as one cleanly delineated change
written to Radiance's own conventions (API shapes, naming, docs and tests) so it can go upstream
unchanged. Standard APIs and upstream's designs come before fork-only ones.

| Branch | Purpose | Needs | Upstream |
|---|---|---|---|
| `patch/cold-cards` | The capabilities cache keys an entry on the engine's version (the rest of #978 is in 2.8.0) | — | [#1053](https://codeberg.org/StillDeadcode/radiance/pulls/1053) (being merged manually) |
| `patch/image-cards` | Image cards state `image_max_batch` (the rest of #981 is in 2.8.0) | — | [#1054](https://codeberg.org/StillDeadcode/radiance/pulls/1054) (being merged manually) |
| `patch/image-refs-context` | An image model's reference count bounded by what `--max-model-len` holds | — | [#993](https://codeberg.org/StillDeadcode/radiance/pulls/993) (being merged manually) |
| `patch/fleet-pool-placement` | Pools route by fit, priority, free cards and `pool-spill`, alongside `balance:`; pool cards list `pool` and state its widest member limits | — | [#994](https://codeberg.org/StillDeadcode/radiance/pulls/994) (being merged manually; closes #984) |
| `patch/device-hole-bufs` | A device miss whose op's buffers are on the card is a hole, so such a model refuses to start instead of aborting at its first request | — | [#1014](https://codeberg.org/StillDeadcode/radiance/pulls/1014) (being merged manually; closes #1013; #1057 duplicates it) |
| `patch/filter-gen-kernels` | libgeneric kernels for the #909 image filters' ops, bf16 `gemm_nt_bias` for any K, and the filters' activations on libr4d and libhalo/libr3d `gemm_nt_bias` (LazySaintDaniel's gfx11 fix), so the upscalers run on RDNA | — | [#1016](https://codeberg.org/StillDeadcode/radiance/pulls/1016) (being merged manually; closes #1015) |
| `patch/load-progress` | A loading model's `/admin/fleet` row and card report `load_progress` (phase, bytes read of total) | — | [#1058](https://codeberg.org/StillDeadcode/radiance/pulls/1058) (being merged manually) |
| `patch/restoration` | An upscale may name its `size` and runs the smallest served scale reaching it; native restoration engines served as #909 image filters through `/v1/images/edits` | — | [#1059](https://codeberg.org/StillDeadcode/radiance/pulls/1059) (size), [#1060](https://codeberg.org/StillDeadcode/radiance/pulls/1060) (both being merged manually) |
| `patch/restoration-video` | Upscaling clips as `/v1/videos` jobs (`input_reference`) in overlapping windows with progress, clip card keys and AAC passthrough | `patch/restoration` | [#1061](https://codeberg.org/StillDeadcode/radiance/pulls/1061) (being merged manually) |
| `patch/engine-seedvr2` | SeedVR2 3B still and clip engine, gfx1201 kernels, `tools/seedvr2_prep.py`, `RAD_BUILD_SEEDVR2` | `patch/restoration-video` | [#1062](https://codeberg.org/StillDeadcode/radiance/pulls/1062) (declined: wants native rad-convert FP8, shared transient buffers, standard kernels, unit tests and parity) |
| `patch/stream-waits` | A refusal during a load wait streams as the endpoint's own error event; streams waiting in a model's queue or for an adapter slot get `: waiting` keepalives | — | [#1072](https://codeberg.org/StillDeadcode/radiance/pulls/1072) (being merged manually) |
| `patch/seedvr2-native` | SeedVR2 3B rebuilt for upstream's review: native rad-convert of the E4M3 checkpoint, standard libgeneric kernels, shared transient buffers, host tests (`seedvr2` arch; replaces `patch/engine-seedvr2` once a GPU parity run passes) | `patch/restoration-video` | to reopen #1062 after GPU parity |
| `patch/kandinsky-vsr` | Kandinsky 6.0 Video SR 2.0 (`kandinsky6sr`): native rad-convert with baked PiFlow steps, VSA top-CDF selection, standard ops, shared transient buffers, host parity on a tiny clip; `RAD_BUILD_KANDINSKY_VSR` | `patch/restoration-video` | after GPU parity |
| `patch/flashvsr` | FlashVSR+ turbo (`flashvsr`): streamed clip windows with history, block-select and block-sparse attention in libref/libgeneric, native rad-convert, shared transient buffers, per-block host parity against the reference; `RAD_BUILD_FLASHVSR` | `patch/restoration-video` | after GPU check; shares the torch reader with SeedVR2 (`port/torch-tensor`) |

On 2.8.0, upstream holds the former `fault-report-reused-va` (#975), `image-response-model` (#976), `fleet-config-check` (#977), `cold-loras` (#979), `operator-metadata` (#980), `image-capacity-error` (#982, in upstream's form), `request-priority` (#983) and `job-id-routing` (#986).

## Research (Outside the Series)

| Branch | State | Needed before `patch/engine-*` |
|---|---|---|
| `maxexcloo/kandinsky-video-sr` | Header-only NABLA block, attention, head and KVAE pieces on 2.5.0, exercised only by parity tests and fixtures; the matched-input second residual still diverges | An arch plugin entry point (`rad_arch_declare`, `rad_declare_restoration` with clip support, `rad_arch_step`), a build target behind `RAD_BUILD_KANDINSKY_VSR`, a converter, and a passing full-stack comparison |
| `maxexcloo/flashvsr-native` | Header-only Turbo LQ projection, sliding-window attention, KV retention and Tiny Decoder pieces in `core/gen` on 2.5.0, exercised only by replay tests; blocks 11–29 and the head are unported | The remaining blocks and head, a streaming driver or plugin entry point on the restoration-video path behind `RAD_BUILD_FLASHVSR`, a converter, and a passing comparison |
