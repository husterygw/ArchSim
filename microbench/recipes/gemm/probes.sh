#!/usr/bin/env bash
# Reuse the independent probe protocols only, writing all results to ArchSim.
set -eu
export OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1 PYTHONDONTWRITEBYTECODE=1
dest=$PWD/outputs/probes/gemm/probes
mkdir -p "$dest" build/probes/gemm
log=$PWD/build/probes/gemm
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
probe(){
 local id=$1 name=$2 script=$3 suffix=$4
 shift 4
 local file="$dest/$name.$suffix"
 if [[ -f $file ]]; then echo "existing $file"; return; fi
 CUDA_VISIBLE_DEVICES=$id python -m "microbench.recipes.gemm.$script" --device "$id" --out "$file" "$@" >"$log/$name.log" 2>&1
}
gpu=${1:?pass one GPU index}
probe "$gpu" fp8 fp8_services json --full-grid
probe "$gpu" deep_input block_services json --family deep --stage input --full-grid
for kind in deep cutlass triton; do
  probe "$gpu" "${kind}_core" block_services json --family "$kind" --stage core
done
probe "$gpu" nvfp4 nvfp4_services jsonl
