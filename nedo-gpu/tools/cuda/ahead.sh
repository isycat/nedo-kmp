#!/bin/sh
# Makes src/vulkanMain/cuda again: every program the library runs through CUDA, in NVIDIA's assembly, PTX. Run it on Linux after a change to a program,
# to fused.h or to what translates them; CudaAheadTest fails until then. It needs cargo and python3, and fetches NVIDIA's compiler, or takes NEDO_NVRTC.
#
# The compiler is an old one on purpose. Its PTX runs on drivers from 550 on, which the library's conditional graphs need anyway; a newer one would ask for
# a newer driver.
set -e
cd "$(dirname "$0")/../.."
(cd tools/cuda && cargo build --release)
if [ -z "$NEDO_NVRTC" ]; then
    nvrtc=build/nvrtc
    [ -d "$nvrtc" ] || python3 -m pip install --quiet --no-deps --target "$nvrtc" nvidia-cuda-nvrtc-cu12==12.4.127
    NEDO_NVRTC=$PWD/$nvrtc/nvidia/cuda_nvrtc/lib/libnvrtc.so.12
    export NEDO_NVRTC
fi
LD_LIBRARY_PATH=$(dirname "$NEDO_NVRTC")
export LD_LIBRARY_PATH
mkdir -p src/vulkanMain/cuda
../gradlew -p .. :nedo-gpu:linkDebugTestLinuxX64
rm -f src/vulkanMain/cuda/*
NEDO_WRITE_AHEAD=src/vulkanMain/cuda build/bin/linuxX64/debugTest/test.kexe --ktest_filter='*CudaAheadTest*'

# The compiler takes what is written in PTX on trust. The assembler, which the driver has too, finds what the oldest cards can not do.
nvcc=build/nvcc
[ -d "$nvcc" ] || python3 -m pip install --quiet --no-deps --target "$nvcc" nvidia-cuda-nvcc-cu12==12.4.131
chmod +x "$nvcc/nvidia/cuda_nvcc/bin/ptxas"
for program in src/vulkanMain/cuda/*.ptx; do "$nvcc/nvidia/cuda_nvcc/bin/ptxas" -m64 -arch sm_80 -o build/assembled "$program"; done
echo "every program assembles"
