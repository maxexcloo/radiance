# Kandinsky ImageSR Fit Prototype

Out-of-tree architecture and reference-kernel plugins for Radiance v2.4.1
(`fe12b49a610b6b7f57f747a84369441a258fabe3`, ABI 46). The prototype runs the
FLUX.1 VAE and x1 Kandinsky transformer tile. `imagesr_trace` records the same
ABI declarations and calls for independent CPU comparison.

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
  `rad-convert` with `kandinsky-imagesr-bf16.recipe`. Use `--layers 1` for
  the reduced loopback test. Add the plugin build's `radiance_home` ahead of
  the installed home and pick `imagesr_ref,libref` for CPU validation.
