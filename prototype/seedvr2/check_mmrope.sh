#!/usr/bin/env bash
# Reuse the CPU block-zero build and immutable source fixture from check_block0_input.sh.
set -eu
if (( $# != 3 )); then
    echo "Usage: $0 NEW_BUILD_DIRECTORY BLOCK0_BUILD_DIRECTORY SOURCE_FIXTURE_DIRECTORY" >&2
    exit 2
fi
build=$(realpath -m "$1")
upstream=$(realpath "$2")
source_dir=$(realpath "$3")
cd "$(dirname "$0")/../.."
mkdir "$build"
mkdir "$build/include"
ln -s "$PWD/arch/common" "$build/include/arch"
compiler=${CXX:-c++}
python=${PYTHON:-python3}
flags=(-std=c++20 -O2 -ffp-contract=off -Iabi -Ilibref -I"$build/include")
"$compiler" "${flags[@]}" -fPIC -shared libref/ref_attn.cpp -Wl,--no-as-needed "$upstream/libref.so" -o "$build/libmmrope_ref.so"
"$compiler" "${flags[@]}" -rdynamic prototype/imagesr/trace.cpp prototype/seedvr2/check_mmrope_trace.cpp -ldl -o "$build/trace"
"$compiler" "${flags[@]}" -fPIC -shared prototype/seedvr2/block0_mmrope.cpp -o "$build/mmrope.so"
"$compiler" "${flags[@]}" -DSEEDVR2_TEST_SHIFTED -fPIC -shared prototype/seedvr2/block0_mmrope.cpp -o "$build/shifted.so"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
"$python" -m prototype.seedvr2.check_block0_input "$source_dir" "$upstream/block0.safetensors" "$upstream/libref.so" "$upstream/trace" "$upstream/block0_input.so" "$upstream/patch_input.so" "$build/selected.safetensors" --full-qkv "$build/full_qkv.safetensors" --residual-fixture "$build/residual.safetensors"
cmp "$upstream/mmrope_inputs.safetensors" "$build/selected.safetensors"
"$python" -m prototype.seedvr2.prepare_mmrope "$source_dir/source.safetensors" "$build/weights.safetensors"
"$python" -m prototype.seedvr2.check_mmrope "$upstream/mmrope_inputs.safetensors" "$build/weights.safetensors" "$build/libmmrope_ref.so" "$build/trace" "$build/mmrope.so" "$build/shifted.so" "$build/full_qkv.safetensors" "$build/joint_qkv.safetensors" --attention-fixture "$build/attention.safetensors"
