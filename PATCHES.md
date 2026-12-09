# Patches

`main` mirrors upstream [Radiance](https://codeberg.org/StillDeadcode/radiance). Each `patch/*`
branch is one feature based on the upstream release tag; `build` merges them in this order and
publishes the image. Upstream status is the owner's decision once a patch is proven.

A patch adds a feature Studio or another of our uses needs, as one cleanly delineated change
written to Radiance's own conventions (API shapes, naming, docs and tests) so it can go upstream
unchanged. Standard APIs and upstream's designs come before fork-only ones.

| Branch | Purpose | Needs | Upstream |
|---|---|---|---|
| `patch/fault-report-reused-va` | Fault reports place an address in a live paged range before a freed one | — | [#975](https://codeberg.org/StillDeadcode/radiance/pulls/975) (being merged manually) |
| `patch/image-cards` | Batch limit (`image_max_batch`), transparency, guidance, step and adapter (`loras`) fields on image and video cards | — | [#981](https://codeberg.org/StillDeadcode/radiance/pulls/981) (being merged manually, without `image_max_batch`) |
| `patch/image-refs-context` | An image model's reference count bounded by what `--max-model-len` holds | — | [#993](https://codeberg.org/StillDeadcode/radiance/pulls/993) |
| `patch/cold-cards` | Capabilities on cold, parked and virtual model cards from the fleet file and `server.capabilities-cache` | — | [#978](https://codeberg.org/StillDeadcode/radiance/pulls/978) (being merged manually; closed #958) |
| `patch/cold-loras` | Cold `GET /v1/loras` answered from `lora-dir` without waking the model | `patch/cold-cards` | [#979](https://codeberg.org/StillDeadcode/radiance/pulls/979) (being merged manually) |
| `patch/operator-metadata` | Operator `metadata:` on model cards and `<stem>.metadata.json` on `/v1/loras` (Radiance never reads them) | `patch/cold-loras` | [#980](https://codeberg.org/StillDeadcode/radiance/pulls/980) (being merged manually) |
| `patch/image-response-model` | Image responses name the model that made them | — | [#976](https://codeberg.org/StillDeadcode/radiance/pulls/976) (being merged manually) |
| `patch/image-capacity-error` | An image whose guidance branches together outgrow the empty KV cache is refused with 400, not 500 | — (conflicts textually with request-priority in `tests/gen_test.cpp`; resolution recorded) | [#982](https://codeberg.org/StillDeadcode/radiance/pulls/982) (being merged manually) |
| `patch/request-priority` | `priority` on image and video requests (priority-then-arrival admission) | — | [#983](https://codeberg.org/StillDeadcode/radiance/pulls/983) (being merged manually) |
| `patch/fleet-config-check` | `POST /admin/reload/check` validates candidate fleet YAML without touching the file or fleet, with `virtual` ids in the reply | — | [#977](https://codeberg.org/StillDeadcode/radiance/pulls/977) (being merged manually) |
| `patch/fleet-variants` | `variants:` derives `<name>-<suffix>` models from one entry | — | Fork-only |
| `patch/fleet-pool-placement` | Pools route by fit, priority, free cards and `pool-spill`, alongside `balance:`; pool cards list `pool` | — (conflicts textually with the cold-cards series and variants; resolution recorded) | [#994](https://codeberg.org/StillDeadcode/radiance/pulls/994) (closes #984) |
| `patch/job-id-routing` | A job id is asked only of the model holding the job | — | [#986](https://codeberg.org/StillDeadcode/radiance/pulls/986) (being merged manually) |
| `patch/filter-gen-kernels` | libgeneric kernels for the #909 image filters' ops (`add_scaled`, `pixel_shuffle`, `pixel_unshuffle`, `conv2d_dw`, `attn_swin`, `attn_xca_map`, `attn_xca_apply`, `gate_mix`, `pool_rows` over long windows), bf16 `gemm_nt_bias` for any K, and libr4d `gemm_nt_bias` activations, so the upscalers run on RDNA | — | [#1016](https://codeberg.org/StillDeadcode/radiance/pulls/1016) (closes #1015) |
| `patch/device-hole-bufs` | A device miss whose op's buffers are on the card is a hole, so such a model refuses to start instead of aborting at its first request | — | [#1014](https://codeberg.org/StillDeadcode/radiance/pulls/1014) (closes #1013) |
| `patch/restoration` | Native restoration engines served as #909 image filters through `/v1/images/edits`; an upscale may name its `size` and runs the smallest served scale reaching it | `patch/job-id-routing` | Not proposed |
| `patch/restoration-video` | Upscaling clips as `/v1/videos` jobs (`input_reference`) in overlapping windows with progress, clip card keys and AAC passthrough (the filter ABI has no clips) | `patch/restoration` | Not proposed |
| `patch/engine-seedvr2` | SeedVR2 3B still and clip engine, gfx1201 kernels, `tools/seedvr2_prep.py`, `RAD_BUILD_SEEDVR2` | `patch/restoration-video` | Not proposed |
## Research (Outside the Series)

| Branch | State | Needed before `patch/engine-*` |
|---|---|---|
| `maxexcloo/kandinsky-video-sr` | Header-only NABLA block, attention, head and KVAE pieces on 2.5.0, exercised only by parity tests and fixtures; the matched-input second residual still diverges | An arch plugin entry point (`rad_arch_declare`, `rad_declare_restoration` with clip support, `rad_arch_step`), a build target behind `RAD_BUILD_KANDINSKY_VSR`, a converter, and a passing full-stack comparison |
| `maxexcloo/flashvsr-native` | Header-only Turbo LQ projection, sliding-window attention, KV retention and Tiny Decoder pieces in `core/gen` on 2.5.0, exercised only by replay tests; blocks 11–29 and the head are unported | The remaining blocks and head, a streaming driver or plugin entry point on the restoration-video path behind `RAD_BUILD_FLASHVSR`, a converter, and a passing comparison |
