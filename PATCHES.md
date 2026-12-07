# Patches

`main` mirrors upstream [Radiance](https://codeberg.org/StillDeadcode/radiance). Each `patch/*`
branch is one feature based on the upstream release tag; `build` merges them in this order and
publishes the image. Upstream status is the owner's decision once a patch is proven.

A patch adds a feature Studio or another of our uses needs, as one cleanly delineated change
written to Radiance's own conventions (API shapes, naming, docs and tests) so it can go upstream
unchanged. Standard APIs and upstream's designs come before fork-only ones.

| Branch | Purpose | Needs | Upstream |
|---|---|---|---|
| `patch/image-masks` | Masked image edits for generators that declare `RAD_GEN_COND_INPAINT` (flux3, qwenimage21) | — | [#957](https://codeberg.org/StillDeadcode/radiance/pulls/957) |
| `patch/image-caps` | Image reference, output-pixel and size-multiple limits on model cards | — | [#956](https://codeberg.org/StillDeadcode/radiance/pulls/956) |
| `patch/image-guidance` | Default guidance, negative-prompt use and step limits on image model cards | `patch/image-caps` | Not proposed |
| `patch/video-caps` | Per-model video frame limits and cadence, image-conditioning and keyframe flags on cards | — | [#955](https://codeberg.org/StillDeadcode/radiance/pulls/955) |
| `patch/cold-cards` | Capabilities on cold, parked and virtual model cards from the fleet file | — | [Issue #958](https://codeberg.org/StillDeadcode/radiance/issues/958) |
| `patch/cold-loras` | Cold `GET /v1/loras` answered from `lora-dir` without waking the model | `patch/cold-cards` | Not proposed |
| `patch/cold-context` | Configured `max-model-len` on cold, parked and virtual model cards | — (conflicts textually with cold-cards and cold-loras; resolution recorded) | [#954](https://codeberg.org/StillDeadcode/radiance/pulls/954) |
| `patch/restoration` | Still-image restoration driver and `/v1/upscales` jobs with status SSE, tile progress, size check and `capabilities.restoration` | — | Not proposed |
| `patch/restoration-video` | Short-clip restoration: clip declaration, MP4 decode and encode, AAC passthrough, video caps | `patch/restoration` | Not proposed |
| `patch/engine-kandinsky-imagesr` | Kandinsky ImageSR engine, reference kernels, recipe, `tools/imagesr_prep.py`, `RAD_BUILD_IMAGESR` | `patch/restoration` | Not proposed |
| `patch/engine-seedvr2` | SeedVR2 3B still and clip engine, gfx1201 kernels, `tools/seedvr2_prep.py`, `RAD_BUILD_SEEDVR2` | `patch/restoration-video` | Not proposed |

## Research (Outside the Series)

| Branch | State | Needed before `patch/engine-*` |
|---|---|---|
| `maxexcloo/kandinsky-video-sr` | Header-only NABLA block, attention, head and KVAE pieces on 2.5.0, exercised only by parity tests and fixtures; the matched-input second residual still diverges | An arch plugin entry point (`rad_arch_declare`, `rad_declare_restoration` with clip support, `rad_arch_step`), a build target behind `RAD_BUILD_KANDINSKY_VSR`, a converter, and a passing full-stack comparison |
| `maxexcloo/flashvsr-native` | Header-only Turbo LQ projection, sliding-window attention, KV retention and Tiny Decoder pieces in `core/gen` on 2.5.0, exercised only by replay tests; blocks 11–29 and the head are unported | The remaining blocks and head, a streaming driver or plugin entry point on the restoration-video path behind `RAD_BUILD_FLASHVSR`, a converter, and a passing comparison |
