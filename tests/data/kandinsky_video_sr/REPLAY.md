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

To locate where errors enter the larger fixture, create a cache directory and set `RAD_KANDINSKY_KVAE_TRACE` to its path. Run the native quarter-rate test against the existing fixture first. Its original numerical checks still report failure. Then run the quarter-rate generator with the same trace directory. It replays each pinned module on the preceding native output using the original 17+4 input split. The `chain` comparison includes errors from preceding modules and `same` compares the single module on matched input. The generator also evaluates the stem using the native FP32 tap order and a separately rounded FP64 convolution. It writes the regenerated oracle in the trace directory so the original remains available for byte comparison.

On the 21×16×16 clip, the FP32 stem first differed at 68,052 of 86,016 values (maximum 5.96e-7). The BF16 stem agreed exactly. Its first residual, `encoder.down.0.block.0`, differed at 24 of 86,016 values (maximum 0.0078125). Evaluating the stem and both BF16 residual convolutions in native tap order reproduced every native value while retaining the pinned residual normalisations, SiLU, padding and addition. This isolates arithmetic at the first divergence in each dtype.

The chained BF16 relative RMS rose from 0.003685 at `encoder.down.1.downsample` to 0.004739 at `encoder.down.2.block.0`, the first crossing of 0.004. On the same native input, block zero measured 0.000184. At the quarter-rate downsampler the corresponding values were 0.005526 and 0.000113. FP32 first exceeded the quarter-rate residual maximum of 5e-5 at `encoder.down.2.block.1` (5.34e-5 chained, 7.06e-5 on matched native input). Whole and segmented native outputs still agreed bit for bit. The regenerated oracle matched SHA-256 `ec0c1142125622cbb1a82cc6e4d7c60f39ce74d895bb15611430bf8bc541a249`. Qualification before `encoder.down.3.block.0` still requires the original chained gates to pass.
