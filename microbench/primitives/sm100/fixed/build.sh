#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../../.."
export PYTHONDONTWRITEBYTECODE=1
cutlass=${CUTLASS_ROOT:?set CUTLASS_ROOT to the CUTLASS checkout}
test "$(git -C "$cutlass" rev-parse HEAD)" = 098de2a652cf8f00fd70b2df54051c7eccbb855a
cmake -S microbench/primitives/sm100 -B build/native -DCUTLASS_ROOT="$cutlass" -DCMAKE_CUDA_ARCHITECTURES=100
cmake --build build/native -j "${JOBS:-4}"
nvcc -O3 -arch=sm_100a microbench/primitives/sm100/fixed/controls.cu -o build/native/controls
nvcc -O3 -arch=sm_100a microbench/primitives/sm100/fixed/auxiliary.cu -o build/native/auxiliary
bin=build/native
src=microbench/primitives/sm100/fixed
cuda=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
g++ -shared -fPIC -O2 "$src/trace.cpp" -I"$cuda/include" -L"$cuda/lib64" -lcupti -Wl,-rpath,"$cuda/lib64" -o "$bin/trace.so"

bash microbench/primitives/sm100/fixed/loops.sh
