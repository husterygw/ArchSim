#!/usr/bin/env bash
# Run from the project root on an idle B200. Collection never publishes profiles.
set -euo pipefail
gpu=${1:?supply GPU index}
old=${2:?supply path to the vLLM 0.24 Python interpreter}
dir=outputs/probes/moe/paths
mkdir -p "$dir"
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
run() {
    local name=$1 module=$2 interpreter=python
    shift 2
    if [[ $name == old* ]]; then interpreter="$old"; fi
    sleep 2
    VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR="$PWD/$dir/$name.cache" \
        python -m microbench.common.clocks "$gpu" "$dir/$name.clock" -- \
        "$interpreter" -m "microbench.recipes.moe.$module" "$@"
}
probe() {
    local name=$1 mode=$2
    shift 2
    run "$name" path_probe "$mode" "$dir/$name.jsonl" "$@"
}

run backend1 backend_audit "$dir/backend1.json"
probe ab1 AB
probe new2 C
probe old2 C
probe tune1 D
probe worker2 E 512 1024 1536 2048 3072 4096 6144 8192 12288 16384 \
    551 710 833 991 1093 1280 1427 1664 1833 1970 2150 2331 2532 2765 2945 3256 3579 \
    3901 4211 4743 5556 6712 7386 8351 9278 10687 11610 13049 14220 15101 15913
probe buckets E 512 768 1024 1280 1536 1792 2048 2560 3072 3584 4096 8192 16384 \
    551 710 833 991 1093 1243 1427 1664 1833 1970 2150 2331 2532 2765 2945 3256 3579 \
    3901 4211 4743 5556 6144 6712 7386 8351 9278 10687 11610 12288 13049 14220 15101 15913
probe modular M 16 64 256 512 1024 2048 3072 4096 6144 8192 12288 16384
probe modularfp F 16 64 256 512 1024 2048 3072 4096 6144 8192 12288 16384
for version in old new; do
    run "${version}same" version_panel "$dir/${version}same.jsonl" nvfp4 fp8 fp8_block
    run "${version}full" version_panel "$dir/${version}full.jsonl" nvfp4_trace
done
