# CUDA, for comparison

Runs the library's solver through CUDA. Set beside NeDO's own CUDA code it shows what the port
costs apart from the graphics API, and what Vulkan and WebGPU cost on top. Nothing that ships uses it.

`src/translate.rs` turns a program into C++ statement by statement (naga reads the WGSL), `src/prelude.h` is what that
C++ is written with, `src/card.rs` runs it on a card and `src/processor.rs` on the processor, with g++.

    cargo build --release                      # here
    NEDO_GPU=cuda test.kexe               # the GPU tests of nedo-gpu, from its directory, on a card
    NEDO_GPU=cuda-on-processor test.kexe  # the same programs without a card

| Variable | What it says |
|---|---|
| `NEDO_CUDA` | Where the library is, if not where cargo leaves it; compiled programs are kept beside it |
| `NEDO_NVRTC`, `NEDO_LIBCUDA` | Where NVIDIA's compiler and driver are, if the system does not find them |
| `NEDO_CUDA_CHECK` | On the processor: also compile every program with NVIDIA's compiler, for this card (`sm_89`) |
| `NEDO_CUDA_ROUNDING` | `loose`, on the processor: every product, quotient and root comes out up to one step of a float off, as on a card. What passes only without it will not pass on every card |
| `NEDO_CUDA_GRAPHS` | `off` launches everything piece by piece, with every search |
| `NEDO_CUDA_SHOW` | With the above: a directory for every program's C++ and machine code, which `nvdisasm` shows |

On the processor every index is checked and what a workgroup shares starts as rubbish, so a program that reads past the
end of a buffer, or memory it never wrote, is caught there. WebGPU hides the first and most drivers the second.

Work that is handed over a second time becomes a CUDA graph (`src/graph.rs`), which the card replays by itself: as in
NeDO's solver a search is a conditional part of it that runs only when a vertex asks, and work the card counts is taken
in turns by as many blocks as it has room for. While programs are timed one by one there are no graphs, since a graph
gives one time for the whole. If a graph can not be made the run fails, since without them it would search everywhere a
search can be. When the card is closed it says how much was replayed.

The library and the tests also build for Windows, from Linux too: `cargo zigbuild --release --target
x86_64-pc-windows-gnu`, and `:nedo-gpu:linkReleaseTestMingwX64`. NVIDIA's compiler is then `nvrtc64_120_0.dll`.

The matrix cores are used as NeDO uses them: `src/fused.h` holds its four network programs, which WGSL cannot say.
`NEDO_NETWORK=fused` chooses them, and only a run with them compares like with like against NeDO's. On the processor
`NEDO_CORES=on` works the WGSL programs for matrix cores out number by number, to check them.
