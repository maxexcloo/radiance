# Patches

`main` mirrors upstream [Radiance](https://codeberg.org/StillDeadcode/radiance). Each `patch/*`
branch is one feature based on the upstream release tag; `build` merges them in this order and
publishes the image. Upstream status is the owner's decision once a patch is proven.

A patch adds a feature Studio or another of our uses needs, as one cleanly delineated change
written to Radiance's own conventions (API shapes, naming, docs and tests) so it can go upstream
unchanged. Standard APIs and upstream's designs come before fork-only ones.

| Branch | Purpose | Needs | Upstream |
|---|---|---|---|
| `patch/fault-report-reused-va` | Fault reports place an address in a live paged range before a freed one | — | [#975](https://codeberg.org/StillDeadcode/radiance/pulls/975) |
| `patch/ltx2-vocoder-names` | Upstream #911 carried until its release: LTX-2 vocoders declared under pre-2.5 container names | — | [#911](https://codeberg.org/StillDeadcode/radiance/pulls/911) (being merged manually); drop on sync |
| `patch/image-masks` | Masked image edits for generators that declare `RAD_GEN_COND_INPAINT` (flux3, qwenimage21) | — | [#957](https://codeberg.org/StillDeadcode/radiance/pulls/957) (being merged manually) |
| `patch/image-caps` | Image batch size (`image_max_batch`), reference count bounded by context, output-pixel and size-multiple limits and transparency (`image_transparent`) on model cards | — | [#956](https://codeberg.org/StillDeadcode/radiance/pulls/956) (being merged manually) |
| `patch/image-guidance` | Default guidance, negative-prompt use and step limits on image model cards | `patch/image-caps` | [#981](https://codeberg.org/StillDeadcode/radiance/pulls/981) (with transparency and adapters) |
| `patch/video-caps` | Per-model video frame limits and cadence, image-conditioning and keyframe flags on cards | — | [#955](https://codeberg.org/StillDeadcode/radiance/pulls/955) (being merged manually) |
| `patch/cold-cards` | Capabilities on cold, parked and virtual model cards from the fleet file | — | [#978](https://codeberg.org/StillDeadcode/radiance/pulls/978) (closes #958) |
| `patch/cold-loras` | Cold `GET /v1/loras` answered from `lora-dir` without waking the model | `patch/cold-cards` | [#979](https://codeberg.org/StillDeadcode/radiance/pulls/979) (stacked on #978) |
| `patch/operator-metadata` | Operator `metadata:` on model cards and `<stem>.metadata.json` on `/v1/loras` (Radiance never reads them) | `patch/cold-loras` | [#980](https://codeberg.org/StillDeadcode/radiance/pulls/980) (stacked on #979) |
| `patch/cold-context` | Configured `max-model-len` on cold, parked and virtual model cards | — (conflicts textually with cold-cards, cold-loras and operator-metadata; resolution recorded) | [#954](https://codeberg.org/StillDeadcode/radiance/pulls/954) (being merged manually) |
| `patch/card-loras` | Whether a generator takes adapters (`capabilities.loras`) on model cards | — | In [#981](https://codeberg.org/StillDeadcode/radiance/pulls/981) |
| `patch/image-response-model` | Image responses name the model that made them | — | [#976](https://codeberg.org/StillDeadcode/radiance/pulls/976) |
| `patch/image-capacity-error` | A request the idle KV cache can never hold is refused with 400, not 500 | — | [#982](https://codeberg.org/StillDeadcode/radiance/pulls/982) |
| `patch/request-priority` | `priority` on image and video requests (priority-then-arrival admission) | — (conflicts textually with image-capacity-error in `tests/gen_test.cpp`; resolution recorded) | [#983](https://codeberg.org/StillDeadcode/radiance/pulls/983) |
| `patch/fleet-config-check` | `POST /admin/reload/check` validates candidate fleet YAML without touching the file or fleet, with `virtual` ids in the reply | — | [#977](https://codeberg.org/StillDeadcode/radiance/pulls/977) |
| `patch/fleet-variants` | `variants:` derives `<name>-<suffix>` models from one entry | — | Fork-only |
| `patch/fleet-pool-placement` | Pools route by fit, priority, free cards and `pool-spill`; pool cards list `pool` | — | Issue [#984](https://codeberg.org/StillDeadcode/radiance/issues/984) (compare with #880 on sync) |
| `patch/restoration` | Restoration driver and synchronous `/v1/images/edits` upscaling in #909's shape at the smallest scale that reaches the target, flat `upscale_*` card keys | — | Not proposed |
| `patch/restoration-video` | Upscaling clips of any length in overlapping windows as `/v1/videos` jobs (`input_reference`), with progress as each window's passes finish, job ids routed to the model holding the job, clip side and size-multiple card keys and AAC passthrough | `patch/restoration` | Not proposed; its job-id routing fix is [#986](https://codeberg.org/StillDeadcode/radiance/pulls/986) |
| `patch/engine-kandinsky-imagesr` | Kandinsky ImageSR engine, reference kernels, recipe, `tools/imagesr_prep.py`, `RAD_BUILD_IMAGESR` | `patch/restoration` | Not proposed |
| `patch/engine-seedvr2` | SeedVR2 3B still and clip engine, gfx1201 kernels, `tools/seedvr2_prep.py`, `RAD_BUILD_SEEDVR2` | `patch/restoration-video` | Not proposed |

## Research (Outside the Series)

| Branch | State | Needed before `patch/engine-*` |
|---|---|---|
| `maxexcloo/kandinsky-video-sr` | Header-only NABLA block, attention, head and KVAE pieces on 2.5.0, exercised only by parity tests and fixtures; the matched-input second residual still diverges | An arch plugin entry point (`rad_arch_declare`, `rad_declare_restoration` with clip support, `rad_arch_step`), a build target behind `RAD_BUILD_KANDINSKY_VSR`, a converter, and a passing full-stack comparison |
| `maxexcloo/flashvsr-native` | Header-only Turbo LQ projection, sliding-window attention, KV retention and Tiny Decoder pieces in `core/gen` on 2.5.0, exercised only by replay tests; blocks 11–29 and the head are unported | The remaining blocks and head, a streaming driver or plugin entry point on the restoration-video path behind `RAD_BUILD_FLASHVSR`, a converter, and a passing comparison |
