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

## First Level-Three Residual

The focused fixture reuses the six-frame, 2×2×512 upstream output and the saved native quarter-rate output. The generator verifies the three input hashes. It loads the six `encoder.down.3.block.0` tensors from byte range [5913177908, 5969809204) of the pinned VAE checkpoint. The 56,631,296-byte FP32 slice has SHA-256 `6b7be363358dc0f90b446762ae70340a1eb6d29b7e84486ce624e5f8c4bfd43c`.

```sh
RAD_KANDINSKY_KVAE_TRACE="$CACHE/quarter-trace" python gen_kvae.py "$CACHE" "$VAE" "$PIPELINE" --level3
RAD_KANDINSKY_KVAE_CACHE="$CACHE" "$TEST" kandinsky_kvae_level3_block0
```

The pinned block and the native block each consume both inputs. The chained comparison measures native output from the carried input against upstream output from the upstream input. All comparisons cover 12,288 output values.

| Input comparison | FP32 maximum / RMS / relative RMS | BF16 maximum / RMS / relative RMS |
| --- | --- | --- |
| Matched upstream | 5.53131e-5 / 4.73529e-6 / 6.29313e-7 | 0.03125 / 0.000315184 / 0.0000419311 |
| Matched native | 5.72205e-5 / 4.72906e-6 / 6.28485e-7 | 0.125 / 0.00126516 / 0.000168341 |
| Chained from RGB | 6.67572e-5 / 9.29939e-6 / 1.23588e-6 | 0.25 / 0.0448668 / 0.00596893 |

The upstream-input BF16 comparison passes all matched-input limits. FP32 exceeds the inherited 5e-5 maximum on both inputs. BF16 on the native input exceeds its 0.03125 maximum and 0.001 RMS limits. Both native chunkings (6 and 5+1) agreed bitwise on both inputs and in both dtypes. Resetting upstream history at the final frame produced RMS error above 0.05 in each case. The focused test retains its four failed numerical checks.

The pinned header places the next residual at [5969809204, 6026440500). After that, the spatial downsampler projects 512 to 1,024 channels on a 6×1×1 grid. Two level-four residuals and two middle residuals preserve that grid. The final RMSNorm, SiLU and causal convolution produce 128 posterior moments, of which the mode uses 64 channels. These downstream shapes are traced from source and weights.

## Level-Three Spatial Output

The next replay runs both 512-channel residuals and the spatial downsampler on the six-frame 2×2 grid. Its two additional pinned FP32 ranges are [5969809204, 6026440500) and [6026440500, 6049517364). The generator checks their SHA-256 hashes. The resulting oracle SHA-256 is `b75a8642e1d742d5f0322dd04b0dcb9850af8c4bc25600cd131bad8723347796`.

```sh
RAD_KANDINSKY_KVAE_TRACE="$CACHE/quarter-trace" python gen_kvae.py "$CACHE" "$VAE" "$PIPELINE" --level3-spatial
RAD_KANDINSKY_KVAE_CACHE="$CACHE" RAD_KANDINSKY_KVAE_LEVEL3_SPATIAL=1 "$TEST" kandinsky_kvae_level3_block0
```

Both input paths produced 6×1×1×1024 (6,144 values). Whole and 5+1 native runs agreed bitwise at both residuals and at the spatial output in FP32 and BF16. Reversing the horizontal input positions changed the upstream spatial output by more than 0.05 RMS in each case. In the table, each isolated operation takes the pinned module's input for the specified path. The RGB comparison includes all earlier native errors.

| Boundary and input | FP32 maximum / RMS / relative RMS | BF16 maximum / RMS / relative RMS |
| --- | --- | --- |
| Isolated block 1, upstream path | 6.86646e-5 / 4.45291e-6 / 5.48841e-7 | 0.0625 / 0.000568275 / 7.01025e-5 |
| Isolated spatial, upstream path | 0.000915527 / 6.96202e-5 / 2.78211e-7 | 0.00390625 / 9.09681e-5 / 3.63627e-7 |
| Isolated block 1, carried path | 6.29425e-5 / 4.34569e-6 / 5.35626e-7 | 0.03125 / 0.000281909 / 3.47835e-5 |
| Isolated spatial, carried path | 0.0010376 / 6.81596e-5 / 2.72374e-7 | 0 / 0 / 0 |
| Spatial output chained from RGB | 0.0010376 / 8.63470e-5 / 3.45053e-7 | 4 / 0.409728 / 0.00163781 |

The first new failing boundary is block 1 on upstream input. Its FP32 maximum exceeds 5e-5 and its BF16 maximum exceeds 0.03125. The spatial operation passes every isolated BF16 limit on both input paths and exceeds the FP32 maximum and absolute RMS limits on both. The replay retains all eleven failed checks, including the four earlier block-zero failures.

The next unexecuted operation is `encoder.down.4.block.0` at [6049517364, 6276026164). The two level-four and two middle blocks each retain 6×1×1×1024. The final normalisation, SiLU and convolution yield 6×1×1×128 moments. The pipeline uses the first 64 channels as the posterior mean and scales by 0.910344004631042, yielding 384 latent values for this fixture. These final shapes follow from the pinned encoder and checkpoint header.
