# Qwen4-35B-A3B conversion

The BF16 [Qwen checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c06f0c19d9411aba77f8d5948f69ae825c7161cb) declares `qwen4_moe`. Its 40-layer graph uses the `qwen4exp` plugin with 256 routed experts, top-8 routing, a hidden width of 2048 and an expert width of 512. The converter reads the BPE vocabulary and chat template from the release’s `tokenizer-compat/` directory.

From a Radiance build with libr4d and libquant, export the BF16 reference with the native MTP block:

```sh
export RADIANCE_HOME="$PWD/build/radiance_home"
build/bin/rad-convert "$CHECKPOINT" --cpu --max-spec 3 \
    --kernels libr4d:libavx:libref -o qwen4-35b-a3b-bf16.rad
```

The [IQR-V4 recipe](../data/recipes/qwen4-35b-a3b-iqr-v4.recipe) uses four-bit trellis codes for routed gate/up projections and the W4NL codebook for their down projections. The MTP layer is block 40. The HC up projection uses 64-column groups, and the PLE table uses the scalar from Qwen’s [35B FP8 release](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/7e689cc8aa1658cac9c3186dacd502852f312385).

Set `CALIB` to the absolute directory of this checkpoint’s BF16-domain RADGRAM2 files. Include the trunk attention or GDN inputs, routed gate/up and down inputs, and the draft attention, attention output and expert inputs. The MTP query, key and value consume the same input. Its shared gate/up and unscattered routed gate/up also consume the same input. Use earlier cast rules for any expert pairs selected for BF16 protection from the new checkpoint’s measurements. Missing Grams can cause libquant to fall back to round-to-nearest, so check the conversion log.

```sh
export CALIB=/path/to/qwen4-35b-bf16-grams
build/bin/rad-convert "$CHECKPOINT" --cpu --max-spec 3 \
    --kernels libr4d:libavx:libref --kv-cache-dtype i8 \
    --recipe data/recipes/qwen4-35b-a3b-iqr-v4.recipe \
    -o qwen4-35b-a3b-iqr-v4.rad
```

The model has eight query heads per KV head and uses four-token QSA pages. The RDNA4 kernel catalogue provides this combination for BF16 and int8 KV caches. With `--max-ctx 4096 --max-tok 128 --max-spec 3 --plan-only`, both cache types resolve offline. The base recipe plans 22,149 logical weights, including 21,353 assigned a quantization rule, and estimates 39.14 GiB before expert protection. The CPU packs the weights while the converter checks the target GPU kernel catalogue. See [MoE calibration](MOE-W4.md#calibration) for the Gram file format and per-expert down-projection fallback.
