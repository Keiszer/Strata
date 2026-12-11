#!/bin/sh
# Build fmt_bench against the live tree's build-hip kernel libraries (same .o files the engine links).
set -eu
WT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
LIVE=/var/home/aaltamirano/Documents/GitHub/strata-mxfp4-rdna
SDK=$LIVE/.venv/lib/python3.15/site-packages/_rocm_sdk_devel
HIPCC=$SDK/bin/hipcc
B=$LIVE/build-hip
OUT=$WT/strata-plans/fmt-bench/fmt_bench
DEFS='-DSTRATA_HAVE_DFLASH2=1 -DSTRATA_HIP_ARCHS="gfx1201" -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_USE_HIP=1 -DSTRATA_VERIFY_MAX_T=16 -DSTRATA_VERSION="0.1.60" -DUSE_PROF_API=1 -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1'
# shellcheck disable=SC2086
$HIPCC -O3 -DNDEBUG -std=c++20 --offload-arch=gfx1201 \
  --rocm-path=$SDK --rocm-device-lib-path=$SDK/lib/llvm/amdgcn/bitcode \
  $DEFS \
  -I$WT/include/strata/hip_compat -I$WT/include -isystem $SDK/include \
  -include $WT/include/strata/hip_compat/cuda_runtime.h \
  -c $WT/strata-plans/fmt-bench/fmt_bench.cu -o $WT/strata-plans/fmt-bench/fmt_bench.o
# shellcheck disable=SC2086
$HIPCC --offload-arch=gfx1201 --rocm-path=$SDK \
  --rocm-device-lib-path=$SDK/lib/llvm/amdgcn/bitcode -O3 -DNDEBUG \
  $WT/strata-plans/fmt-bench/fmt_bench.o \
  $B/libstrata_kernels.a $B/libstrata_core.a \
  $SDK/lib/libamdhip64.so.7.2.53210-41ce572d55 \
  -o $OUT
echo "built $OUT"
