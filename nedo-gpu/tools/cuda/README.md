# The library's programs for CUDA

On an NVIDIA card the library computes through CUDA: `CudaGpu` in `src/vulkanMain` calls the driver, which brings all of CUDA that
it needs. The programs it runs are made here, ahead of time, and lie in `src/vulkanMain/cuda` as PTX, NVIDIA's assembly, which the driver makes
into what its card runs. They are for cards from Ampere (2020, such as the RTX 30 series) on and drivers from version 550 on. Anywhere else the library uses Vulkan.

`src/translate.rs` turns a program into C++ statement by statement (naga reads the WGSL), `src/prelude.h` is what that C++ is written with,
`src/compiler.rs` has NVIDIA's compiler make it into PTX, and `src/processor.rs` runs it on the processor, with g++.

    ./ahead.sh                            # makes src/vulkanMain/cuda again, after a change to any program or to what is here
    cargo build --release                 # the library that the tests load
    NEDO_GPU=cuda test.kexe               # the GPU tests of nedo-gpu, from its directory, on a card
    NEDO_GPU=cuda-on-processor test.kexe  # the same programs without a card

`CudaAheadTest` has the solver ask for every program it can need, for cloth and bodies of all kinds, and fails where one was not made, or not
from the sources as they are. To keep them few, a number that goes with the scene is no part of a program: `given` in `Scene.kt` names it, and it is
set when the program is loaded. Networks of other shapes than the published one, and with `bodyAsPlanes` bodies of more than 256 parts, were not made
and are refused. The tests have programs of their own, which are made when they run.

| Variable | What it says |
|---|---|
| `NEDO_CUDA` | Where the library is, if not where cargo leaves it; compiled programs are kept beside it |
| `NEDO_NVRTC`, `NEDO_LIBCUDA` | Where NVIDIA's compiler and driver are, if the system does not find them |
| `NEDO_AHEAD` | `off` makes every program when it is needed instead of taking those made ahead of time |
| `NEDO_CUDA_CHECK` | On the processor: also compile every program with NVIDIA's compiler |
| `NEDO_CUDA_ROUNDING` | `loose`, on the processor: every product, quotient and root comes out up to one step of a float off, as on a card. What passes only without it will not pass on every card |
| `NEDO_CUDA_SHOW` | With the check: a directory for every program's C++ and PTX |

On the processor every index is checked and what a workgroup shares starts as rubbish, so a program that reads past the
end of a buffer, or memory it never wrote, is caught there. WebGPU hides the first and most drivers the second.

Work that is handed over a second time becomes a CUDA graph (`CudaGraph`), which the card replays by itself: as in
NeDO's solver a search is a conditional part of it that runs only when a vertex asks, and work the card counts is taken
in turns by as many blocks as it has room for. While programs are timed one by one there are no graphs, since a graph
gives one time for the whole. The tests say how much was replayed.

The library and the tests also build for Windows, from Linux too: `cargo zigbuild --release --target
x86_64-pc-windows-gnu`, and `:nedo-gpu:linkReleaseTestMingwX64`. NVIDIA's compiler is then `nvrtc64_120_0.dll`.

The matrix cores are used as NeDO uses them: `src/fused.h` holds its four network programs, which WGSL cannot say. On the processor
`NEDO_CORES=on` works the WGSL programs for matrix cores out number by number, to check them.
