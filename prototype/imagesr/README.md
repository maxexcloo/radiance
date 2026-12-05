# Kandinsky ImageSR Fit Prototype

Out-of-tree architecture and reference-kernel plugins for Radiance v2.5.0
(`e96d7d3f0f510e583c915d0cf1e2752199064b24`, ABI 47). The prototype runs the
FLUX.1 VAE and Kandinsky transformer for x1, x2 and x4 tiles.
`imagesr_trace` records the same ABI declarations and calls for independent
CPU comparison. Pass the factor as the final argument to the trace tool.

## Build & Compare

Point CMake at the Radiance install prefix and build the two plugins and trace
tool. Use `-DCMAKE_CXX_FLAGS=-DIMAGESR_FIT_TILE=64` for the reduced one-block
fixture. Keep weights, converted bundles and fixtures outside Git.

```sh
cmake -S prototype/imagesr -B /tmp/imagesr-fit-build -DCMAKE_PREFIX_PATH=/opt/radiance
cmake --build /tmp/imagesr-fit-build
```

Use Kandinsky's source revision `968896e3842cfba27ec459ece48091fb9d698d5c`
with its weights revision `44f95143faaac940723baba66e82ad01e8f0cba7`.
Apply `reference-cpu.patch` to the Python checkout and install it with
Diffusers 0.41.0 and PyTorch 2.12.0 CPU. The patch allows CPU BF16 autocast
through the original CUDA guard. CPU fixtures use the same pipeline math
and remain qualified against that CPU baseline.

- `record_reference.py WEIGHTS OUTPUT` records production-sized x1, x2 and
  x4 tensors. `--vae-only` records the 64 × 80 VAE fixture.
- `record_block.py TRANSFORMER OUTPUT` records a single real block at 64 × 64.
  `--vae VAE_DIR` also records the matching decoded image.
- `check_vae.py PLUGIN TRACE LIBREF VAE_WEIGHTS FIXTURE` replays the VAE through
  Radiance's host reference ops. Add `--transformer TRANSFORMER_WEIGHTS
  --custom-kernels IMAGESR_REF` for the one-block comparison.
- `prepare_conversion.py WEIGHTS STAGING` stages a textless checkpoint for
  `rad-convert` with `kandinsky-imagesr-bf16.recipe`. It stages the checkpoint's
  timestep and output modulation for each factor. Use `--layers 1` for
  the reduced loopback test. Add the plugin build's `radiance_home` ahead of
  the installed home and pick `imagesr_ref,libref` for CPU validation.

## gfx1201 Kernel Parity

Configure the plugin with `-DIMAGESR_WITH_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201`
and use the same ROCm toolchain as the engine. The build adds
`imagesr_gfx1201.so` alongside `imagesr_ref.so`.

Record on the CPU with the full x1 bundle, then replay on gfx1201. Add the
plugin build's `radiance_home` ahead of the engine's installed home for both
commands. The fixture covers the five custom ops at their tile geometry, with
synthetic seeded operands from the model's declarations.

```sh
ROCR_VISIBLE_DEVICES=99 rad-kbench -m imagesr-full-x1.rad --kernels imagesr_ref,libref --ref imagesr_ref --op imagesr_ --max-tok 4096 --record imagesr-gfx1201.rkb
rad-kbench --fixture imagesr-gfx1201.rkb --kernels imagesr_gfx1201,imagesr_ref --ref imagesr_ref --op imagesr_ --strict --all-rows --no-ref
```

## Restoration API

The ImageSR build of the downstream container serves `POST /v1/upscales` for
a configured TP1 ImageSR model. Send multipart fields `model`, `source`
(PNG, JPEG or WebP) and either `scale` (1, 2 or 4) or `size` (`WIDTHxHEIGHT`).
The default scale is 1. The result is PNG.

Send one `Idempotency-Key` per job to retry a submission. Poll
`GET /v1/upscales/{id}` and fetch `GET /v1/upscales/{id}/content` once it
completes. For SSE, use `GET /v1/upscales/{id}?stream=true`. Each
`upscale.updated` event carries the latest status object. The stream ends on
completion, failure or cancellation. Disconnecting leaves the job running.
`DELETE /v1/upscales/{id}` requests cancellation or removes a
finished job. Completed results are retained for up to ten minutes, within
the job cache limit.
