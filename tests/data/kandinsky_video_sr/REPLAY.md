# Kandinsky DX Replay

Run from this directory with the CPU Torch and Diffusers reference environment active. Set `SRC` to `transformer_kandinsky6_sr.py` from Diffusers commit `95f9b8925c34469ccac829866d7ad4e3fca1bd89`, `CACHE` to a local weight cache, and `TEST` to the built `kandinsky_nabla_test` executable. The generator verifies the transformer source hash.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python gen_attention.py "$SRC" "$CACHE" --dx
RAD_KANDINSKY_DX_CACHE="$CACHE" "$TEST" kandinsky_dx_projection
```

The full-stack replay starts from the 384-token patch-embedding fixture. Generate its block-zero and block-one packs with `--chain` once. Stage each additional block explicitly. Each staging call reads two contiguous payload ranges totalling 99,148,288 bytes from the pinned checkpoint and writes an 88,116,480-byte BF16 pack. Keep the source slices for the independent PyTorch replay. Staging indices 2–31 requires approximately 2.97 GB of additional checkpoint transfers and 5.62 GB of cache space.

```sh
python gen_attention.py "$SRC" "$CACHE" --chain
(set -e; for i in $(seq 2 31); do python stage_block.py "$CACHE" "$i"; done) && python gen_attention.py "$SRC" "$CACHE" --stack 32
RAD_KANDINSKY_DX_CACHE="$CACHE" RAD_KANDINSKY_STACK_DEPTH=32 "$TEST" kandinsky_dx_projection
```

Set `RAD_KANDINSKY_DX_OUTPUT` to a file path to retain the native output as contiguous little-endian BF16 in latent-grid order. The native runner executes indices 0 through 31 in order and releases each pack before loading the next. The oracle resumes at the pinned block-zero output in `chain.bin` and loads each subsequent original source slice by tensor name. Both paths then run the final head and compare every BF16 DX value in latent-grid order. For the bounded prefix replay, use depth 2 in both commands and omit the staging loop. The reference attention uses dense masked FP32 math on the fixture.

## KVAE Encoder Input

Set `VAE` to `src/diffusers/models/autoencoders/autoencoder_kandinsky6_sr.py` and `PIPELINE` to `src/diffusers/pipelines/kandinsky6/pipeline_kandinsky6_sr.py` at the same Diffusers commit. The generator checks both source hashes and eight weight ranges (22,564,864 payload bytes total). It exercises the stem, both level-zero residual blocks and the spatial downsampler on a 21-frame RGB clip, then the level-one residuals, the first temporal downsampler and the first 256-channel level-two residual. The downsampler preserves time and halves each spatial axis. The cache holds the weights and oracle outputs.

```sh
python gen_kvae.py "$CACHE" "$VAE" "$PIPELINE"
RAD_KANDINSKY_KVAE_CACHE="$CACHE" "$TEST" kandinsky_kvae_encoder_input
```

The first level-one block widens 32 channels to 128 with a causal convolution and a learned pointwise skip. The second block retains 128 channels. Level-one downsampling keeps the initial frame and pairs subsequent frames. The 17+4 and 1+16+4 splits yield 9+2 and 1+8+2 outputs. Level two begins with a 256-channel residual on the resulting 11 frames. Its next block is `encoder.down.2.block.1`, followed by the second temporal downsampler. The encoder compresses time at levels 1 and 2. Its final `encoder.conv_out` projects 1,024 channels to 128 posterior moments. The pipeline takes the 64-channel mode and multiplies by `0.910344004631042`.

## KVAE Quarter-Rate Replay

Use the larger 21-frame, 16×16 RGB clip to exercise both compressing levels with the same trained weights. The two additional FP32 ranges from VAE revision `97dec7ebe8b617aecbaac1938d265c7b6cdb35a3` are [5889048372, 5903208244) for `encoder.down.2.block.1` and [5903208244, 5913177908) for its downsampler. The generator verifies their SHA-256 hashes and caches the 24,129,536 additional bytes.

```sh
python gen_kvae.py "$CACHE" "$VAE" "$PIPELINE" --quarter
RAD_KANDINSKY_KVAE_CACHE="$CACHE" RAD_KANDINSKY_KVAE_QUARTER=1 "$TEST" kandinsky_kvae_encoder_input
```

At level two the 11×4×4 grid has 256 channels. The second residual preserves it, then the downsampler emits 6×2×2 with 512 channels. The 17+4 split emits 5+1 frames and the 1+16+4 split emits 1+4+1. The replay checks both against whole-clip execution and feeds each new transition its upstream input separately. The next learned boundary is `encoder.down.3.block.0` on that six-frame grid. Level three retains time and halves the spatial axes again before the final encoder level and posterior moments.

The recorded replay matched native chunk partitions bit for bit in FP32 and BF16. The chained quarter-rate BF16 result exceeded the 0.004 relative RMS limit at 0.005526 (absolute RMS 0.040427, maximum 0.25). On upstream input the same downsampler had absolute RMS 0.003598 and maximum 0.125. The FP32 chained output had absolute RMS 0.00000782 and maximum 0.00004196. The optional quarter-rate test retains its failing numerical limits for diagnosis. To localise the carried BF16 difference, compare the 16×16 fixture at the preceding encoder boundaries before changing either operator or tolerance.
