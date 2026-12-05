#!/usr/bin/env bash
# Reuse the CPU libref build and the qualified attention and residual fixture.
set -eu
if (( $# < 5 || $# > 6 )); then
    echo "Usage: $0 NEW_BUILD BLOCK0_BUILD TIME_SOURCE ATTENTION_DIRECTORY RESIDUAL_SOURCE [FEEDFORWARD_SOURCE]" >&2
    exit 2
fi
build=$(realpath -m "$1")
upstream=$(realpath "$2")
time_source=$(realpath "$3")
attention=$(realpath "$4")
source_file=$(realpath "$5")
if (( $# == 6 )); then ff_source=$(realpath "$6"); fi
cd "$(dirname "$0")/../.."
mkdir "$build"
mkdir "$build/include"
ln -s "$PWD/arch/common" "$build/include/arch"
compiler=${CXX:-c++}
python=${PYTHON:-python3}
flags=(-std=c++20 -O2 -ffp-contract=off -Iabi -I"$build/include" -fPIC -shared)
"$compiler" "${flags[@]}" prototype/seedvr2/block0_residual.cpp -o "$build/residual.so"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
"$python" -m prototype.seedvr2.prepare_block0_residual "$source_file" "$time_source" "$build/weights.safetensors"
reference_args=()
if (( $# == 6 )); then reference_args=(--reference-output "$build/reference_post_attention.safetensors"); fi
"$python" -m prototype.seedvr2.check_block0_residual "$source_file" "$time_source" "$attention" "$build/weights.safetensors" "$upstream/libref.so" "$upstream/trace" "$build/residual.so" "$build/post_attention.safetensors" "${reference_args[@]}"
if (( $# == 6 )); then
    "$compiler" "${flags[@]}" prototype/seedvr2/block0_feedforward.cpp -o "$build/feedforward.so"
    "$python" -m prototype.seedvr2.prepare_block0_feedforward "$ff_source" "$time_source" "$build/mlp_weights.safetensors"
    "$python" -m prototype.seedvr2.check_block0_feedforward "$ff_source" "$time_source" "$build/post_attention.safetensors" "$build/reference_post_attention.safetensors" "$build/mlp_weights.safetensors" "$upstream/libref.so" "$upstream/trace" "$build/feedforward.so" "$build/mlp_product.safetensors" "$build/block0_hidden.safetensors"
fi
