#!/bin/bash
set -eu
cd "$(dirname "$0")/../../../.."
g=microbench/primitives/sm100/gemm
mkdir -p build/native/round2
for s in 2 3; do
  for probe in loop waits; do
    opt=()
    if [ "$probe" = waits ];then opt+=(-DSAMPLE_TILE_WAITS);fi
    nvcc -std=c++17 -O3 -gencode=arch=compute_100a,code=sm_100a --expt-relaxed-constexpr -lineinfo \
      -I"$g" -I"$CUTLASS_ROOT/include" \
      -DCONFIG_BK=64 -DCONFIG_BN=64 -DGROUP=1 -DPERSISTENT=0 -DSTAGES="$s" -DPHASE_LOOP_ONLY "${opt[@]}" \
      "$g/fixed.cu" -lcublas -lcuda -o "build/native/round2/$probe$s" &
    pids+=($!)
  done
done
for pid in "${pids[@]}";do wait "$pid";done
nvcc -O3 -arch=sm_100a microbench/primitives/sm100/fixed/envelope.cu -o build/native/round2/envelope
