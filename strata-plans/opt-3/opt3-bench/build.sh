#!/bin/sh
set -eu
LIVE=/var/home/aaltamirano/Documents/GitHub/strata-mxfp4-rdna
SDK=$LIVE/.venv/lib/python3.15/site-packages/_rocm_sdk_devel
HIPCC=$SDK/bin/hipcc
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
DEFS='-DSTRATA_HAVE_DFLASH2=1 -DSTRATA_HIP_ARCHS="gfx1201" -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_USE_HIP=1 -DSTRATA_VERIFY_MAX_T=16 -DSTRATA_VERSION="0.1.60" -DUSE_PROF_API=1 -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1'
$HIPCC -O3 -DNDEBUG -std=c++20 --offload-arch=gfx1201 --rocm-path=$SDK --rocm-device-lib-path=$SDK/lib/llvm/amdgcn/bitcode $DEFS -I$LIVE/include/strata/hip_compat -I$LIVE/include -isystem $SDK/include -include $LIVE/include/strata/hip_compat/cuda_runtime.h -c $HERE/opt3_bench.cu -o $HERE/opt3_bench.o
$HIPCC --offload-arch=gfx1201 --rocm-path=$SDK --rocm-device-lib-path=$SDK/lib/llvm/amdgcn/bitcode -O3 -DNDEBUG $HERE/opt3_bench.o $HERE/libs/libstrata_kernels.a $HERE/libs/libstrata_core.a $SDK/lib/libamdhip64.so.7.2.53210-41ce572d55 -lpthread -o $HERE/opt3_bench
echo built $HERE/opt3_bench
nm -C $HERE/opt3_bench | grep -i "ple_rows160" || true
