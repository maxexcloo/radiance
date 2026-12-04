#!/usr/bin/env bash
# Reuse the qualified CPU kernels and fetch only the requested block's source shard separately.
set -eu
if (( $# != 8 )); then
    echo "Usage: $0 NEW_BUILD INPUT_BUILD ATTENTION_BUILD INPUT_SOURCE RESIDUAL_SOURCE MLP_SOURCE BLOCK1_SOURCE BLOCK0_HIDDEN" >&2
    exit 2
fi
build=$(realpath -m "$1")
shift
args=()
for path in "$@"; do args+=("$(realpath "$path")"); done
cd "$(dirname "$0")/../.."
mkdir "$build"
mkdir "$build/include"
ln -s "$PWD/arch/common" "$build/include/arch"
compiler=${CXX:-c++}
flags=(-std=c++20 -O2 -ffp-contract=off -Iabi -I"$build/include")
"$compiler" "${flags[@]}" -fPIC -shared prototype/seedvr2/nadit_block.cpp -o "$build/block.so"
"$compiler" "${flags[@]}" -Drad_meta_geti=imagesr_meta_geti -c prototype/imagesr/trace.cpp -o "$build/base_trace.o"
"$compiler" "${flags[@]}" -DSEEDVR2_STACK_TRACE -rdynamic "$build/base_trace.o" prototype/seedvr2/check_mmrope_trace.cpp -ldl -o "$build/trace"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
"${PYTHON:-python3}" -m prototype.seedvr2.check_nadit_blocks "$build" "${args[@]}"
