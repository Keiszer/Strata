#!/bin/sh
set -eu
export LD_LIBRARY_PATH=/var/home/aaltamirano/Documents/GitHub/strata-mxfp4-rdna/.venv/lib/python3.15/site-packages/_rocm_sdk_devel/lib:/var/home/aaltamirano/Documents/GitHub/strata-mxfp4-rdna/.venv/lib/python3.15/site-packages/_rocm_sdk_libraries_gfx120X_all/lib
echo "load_before $(cat /proc/loadavg)"
flock -w 3600 /var/home/aaltamirano/strata-bench.lock ./opt3_bench --seedoff 999983001 --ple "/run/media/system/BigDrive/Strata/models/coder-pruned-mxfp4/Qwen3.8-Flash-Next-Coder-pruned-MXFP4-00003-of-00006.gguf" --reps 7 --tokens 256 > results-raw.jsonl 2> run-full.log
echo "exit=$?"
echo "load_after $(cat /proc/loadavg)"
