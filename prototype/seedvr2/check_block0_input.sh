#!/usr/bin/env bash
# Build only the CPU fixture. Optional second argument reuses previously fetched source tensors.
set -eu
if (( $# < 1 || $# > 2 )); then
    echo "Usage: $0 NEW_BUILD_DIRECTORY [EXISTING_FIXTURE_DIRECTORY]" >&2
    exit 2
fi
build=$(realpath -m "$1")
fixture=$(realpath -m "${2:-$build/fixture}")
cd "$(dirname "$0")/../.."
mkdir "$build"
mkdir "$build/include"
ln -s "$PWD/arch/common" "$build/include/arch"
compiler=${CXX:-c++}
python=${PYTHON:-python3}
flags=(-std=c++20 -O2 -ffp-contract=off -Iabi -Ilibref -I"$build/include")
objects=()
for unit in ref_audio ref_elementwise ref_gemm ref_gen ref_ltx; do
    "$compiler" "${flags[@]}" -fPIC -c "libref/$unit.cpp" -o "$build/$unit.o"
    objects+=("$build/$unit.o")
done
"$compiler" -shared "${objects[@]}" -o "$build/libref.so"
"$compiler" "${flags[@]}" -rdynamic prototype/imagesr/trace.cpp -ldl -o "$build/trace"
for unit in patch_input block0_input; do
    "$compiler" "${flags[@]}" -shared -fPIC "prototype/seedvr2/$unit.cpp" -o "$build/$unit.so"
done
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
if (( $# == 1 )); then
    "$python" -m prototype.seedvr2.fetch_block0_fixture "$fixture"
fi
"$python" -m prototype.seedvr2.prepare_block0_input "$fixture/source.safetensors" "$fixture/pos_emb.pt" "$build/block0.safetensors"
"$python" -m prototype.seedvr2.check_block0_input "$fixture" "$build/block0.safetensors" "$build/libref.so" "$build/trace" "$build/block0_input.so" "$build/patch_input.so" "$build/mmrope_inputs.safetensors"
