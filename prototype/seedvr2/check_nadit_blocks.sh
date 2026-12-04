#!/usr/bin/env bash
# Reuse the qualified CPU kernels and fetch only the requested block's source shard separately.
set -eu
if (( $# != 8 && $# != 11 )); then
    echo "Usage: $0 NEW_BUILD INPUT_BUILD ATTENTION_BUILD INPUT_SOURCE RESIDUAL_SOURCE MLP_SOURCE BLOCK1_SOURCE BLOCK0_HIDDEN [BLOCK10_SOURCE BLOCK31_SOURCE PINNED_HEADER]" >&2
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
python=${PYTHON:-python3}
"$python" -m prototype.seedvr2.check_nadit_blocks "$build" "${args[@]:0:7}"
if (( ${#args[@]} == 10 )); then
    attention_build=${args[1]}
    time_source=${args[2]}
    "$python" -m prototype.seedvr2.check_shared_blocks "$build" "$attention_build/libmmrope_ref.so" "$time_source" "$build/block1_19x29.safetensors" "${args[7]}" "${args[8]}" "$build/shared"
    "$python" -m prototype.seedvr2.plan_nadit_blocks "${args[9]}" "$build" > "$build/conversion-plan.txt"
    tail -1 "$build/conversion-plan.txt"
fi
