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
| `port/h3-image-canvas` | MiniMax-H3-Image's canvas and references sized as the reference does: an image under 2048x2048 of area made on that canvas and resized back, references' short edges brought into [1024, 2048] and cut to whole patches from the top-left, the vision tower's at 1024, 4:1 at most; a whole reference picture's latent rows fold | — | [#1327](https://codeberg.org/StillDeadcode/radiance/pulls/1327) |
| `port/ar-ipc-leak` | An unload states the host memory it gave back (#1219, its first commit, is in 2.10.0); the same commit is `port/unload-host-log` for the PR | — | [#1328](https://codeberg.org/StillDeadcode/radiance/pulls/1328) |
| `port/lora-shared-down` | A LoRA module split across row ranges of one base module (H3's `mlp.fc1` onto the SwiGLU halves) counts its rank once, so a rank-16 file fits a rank-16 slot exactly | — | [#1325](https://codeberg.org/StillDeadcode/radiance/pulls/1325) |
| `port/lora-host-margin` | An adapter read while the model serves keeps the engine's own `host-headroom-mib`, not the fleet's 8 GiB load floor, which the fleet fills host memory down to when it places H3 | — | [#1326](https://codeberg.org/StillDeadcode/radiance/pulls/1326) |
| `port/request-defaults` | Per-model `request-defaults:` (steps, guidance, size, adapters, rebalance, latent upscale) filled into image and video requests that leave them out, shown on the card; a virtual id's lie over its member's | — | [#1329](https://codeberg.org/StillDeadcode/radiance/pulls/1329) |
| `port/card-fields` | Cards state rebalance values, latent upscale limits and recommended step/guidance ranges; `/v1/loras` states adapter ranks; the image request log line shows guidance and rebalance | `port/request-defaults` | [#1330](https://codeberg.org/StillDeadcode/radiance/pulls/1330) |
| `port/audio-card` | Speech and music cards state their kind, longest duration, instruction and voice fields, reference limit and output formats | — | [#1331](https://codeberg.org/StillDeadcode/radiance/pulls/1331) |
| `port/subject-mask` | `POST /v1/images/mask` returns a subject mask, or the picture with it as alpha, from a U²-Net or IS-Net model; adds the dilated im2col and max-pool ops it needs | — | [#1332](https://codeberg.org/StillDeadcode/radiance/pulls/1332) |
| `port/failed-retry` | A failed model is listed as cold once its retry hold is over | — | [#1354](https://codeberg.org/StillDeadcode/radiance/pulls/1354) |
| `port/tower-disk` | `--vision-tower-placement disk`: per-request encoder towers are read from the container each request through pinned staging instead of pinned in host RAM | — | [#1379](https://codeberg.org/StillDeadcode/radiance/pulls/1379) |
| `port/documents-card` | Chat cards state whether the model reads attached documents | — | [#1384](https://codeberg.org/StillDeadcode/radiance/pulls/1384) |
| `port/moss-edit` | MOSS Image edits: reference pictures as a t=0 prefix, `--edit-lora` applied on edits, prompts past the declared text rows refused | — | [#1386](https://codeberg.org/StillDeadcode/radiance/pulls/1386) |
| `port/quokka` | Matilda Quokka 1: `quokka` read as qwen35 with its f32 relay after layer `relay_after_layer`, and an IQ8R recipe | — | [#1393](https://codeberg.org/StillDeadcode/radiance/pulls/1393) |
| `port/h3-image-schedule` | MiniMax-H3-Image steps on `pipeline.sample_sigmas` apart from its heads' grid (`pdd_config.sigmas`), so a few-step merge runs | — | [#1392](https://codeberg.org/StillDeadcode/radiance/pulls/1392) |
| `port/fits-later` | A load short of host memory only because unpinned models hold it fails as retryable `insufficient_memory` (503 + Retry-After), not `unsupported` | — | [#1401](https://codeberg.org/StillDeadcode/radiance/pulls/1401) |
| `port/lora-bare-ab` | Generator adapters whose factors are named bare `.lora_A` / `.lora_B` (MOSS-Image edit adapters) load instead of being refused | — | [#1406](https://codeberg.org/StillDeadcode/radiance/pulls/1406) |
| `port/tokens-noload` | Token-count endpoints answer from the tokenizer and template for a chat model that is not loaded, without loading it | — | [#1409](https://codeberg.org/StillDeadcode/radiance/pulls/1409) |
| `port/image-pdfium` | The image is built with pdfium (`rad-pdf`), so `documents: true` reads PDFs | — | [#1410](https://codeberg.org/StillDeadcode/radiance/pulls/1410) |
| upstream `pull/1394/head` (bbf93b22) | NemoChonk Nano support, another contributor's PR, merged unchanged for the NemoChonk Nano fleet entry | — | [#1394](https://codeberg.org/StillDeadcode/radiance/pulls/1394) |

On 2.10.0, upstream holds the former `torch-tensor` (#1077), `engine-seedvr2` (#1062), `flashvsr` (#1100), `kandinsky-vsr` (#1101), `video-card-steps` (#1132), `filter-gen-kernels` (#1093), `pool-fit-n` (#1141), `refusal-operands` (#1143), `load-retry` (#1179), `pool-ref-int` (#1180), `load-error-code` (#1183), `gen-canvas` (#1200), H3-Image (#1275), `zimage` (#1218), `load-host-queue` (#1242), `load-wait-memory` (#1249), `card-loras` (#1248), `restoration-caps` (#1251), `load-cancel` (#1256), `load-exclusive` (#1276) and vick2djax's IPC export fix (#1219), each as upstream wrote it. `load-spare-busy` (#1263) was declined (it races the stream keepalive gap, and an explicit `?wait=0` load must not be dropped) and is dropped.

On 2.9.0, upstream holds the former `cold-cards` (#1053), `image-cards` (#1054), `image-refs-context` (#993), `fleet-pool-placement` (#994), `device-hole-bufs` (#1014), the kernels of `filter-gen-kernels` (#1016), `load-progress` (#1058), `restoration` (#1059, #1060), `restoration-video` (#1061), `stream-waits` (#1072), Ideogram 4.6 (#1066) and libr3d's head-256 dense attention (#1071). On 2.8.0 it took `fault-report-reused-va` (#975), `image-response-model` (#976), `fleet-config-check` (#977), `cold-loras` (#979), `operator-metadata` (#980), `image-capacity-error` (#982), `request-priority` (#983) and `job-id-routing` (#986).
