#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
out="$PWD/build/probes"
mkdir -p "$out"
src=microbench/primitives/sm100
nvcc -O3 -std=c++17 -arch=sm_100a -lineinfo "$src/attention/kv_bandwidth.cu" -lcuda -o "$out/kv"
cmake -S "$src" -B build/native -DCUTLASS_ROOT="${CUTLASS_ROOT:?}" -DCMAKE_CUDA_ARCHITECTURES=100
cmake --build build/native -j3 --target fixed_ring fixed_s2 launch_cost
mkdir -p "$out/gemm"
cp build/native/gemm/{fixed_ring,fixed_s2,launch_cost} "$out/gemm/"
nvcc -O3 -std=c++17 -arch=sm_100a -lineinfo microbench/primitives/sm100/memory.cu -o "$out/memory"
nvcc -std=c++17 -O3 -arch=sm_100a -I"$src/gemm" microbench/primitives/sm100/store_burst.cu -lcuda -lcublas -o "$out/burst"
