# What this repository holds that others made

Every file here that comes from elsewhere is listed below with its origin and licence. The code
of this repository itself is AGPL 3.0 (see `LICENSE`). Code ported from an Apache 2.0 project says so in its header comment
and is listed here too.

| What | From | Licence | Where it is here |
| --- | --- | --- | --- |
| NeDO optimizer weights `checkpoints/2026-12-05.pt` (SHA-256 `2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f`) | https://github.com/zhojyu/nedo at `c0338503e5b4097ee12d0521282b36fe25a67be0`, by Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin and Anka He Chen | Apache 2.0, `nedo/LICENSE` | `nedo/checkpoints/`, embedded in `nedo-weights` by the build |
| The NeDO solver this solver is ported from: network, energies, contact, Planar DAT and the step loop | https://github.com/zhojyu/nedo, same commit | Apache 2.0, `nedo/LICENSE` | Kotlin in `nedo-sim`, WGSL and GLSL in `nedo-gpu`, C++ in `nedo-gpu/tools/cuda` |
| Divide and Truncate and the separating-plane routines, which the NeDO code adapted | https://github.com/newton-physics/newton, Copyright (c) 2025-2026 The Newton Developers | Apache 2.0, `nedo/LICENSE` (the same text) | Kotlin in `nedo-sim` |
| Closest points between two edges | https://github.com/NVIDIA/warp (`closest_point_edge_edge`), Copyright (c) NVIDIA Corporation | Apache 2.0, `nedo/LICENSE` (the same text) | `nedo-sim`, `Closest.kt` |
| Network parity fixture `tests/fixtures/gnn-parity.json` | https://github.com/scottstts/nedo-web-sim at `c212dd2e7b111f5761053e7db6a81b5aaef56c4c` | Apache 2.0, `nedo-web-sim/LICENSE` and `nedo-web-sim/NOTICE` | `nedo-web-sim/tests/fixtures/`, turned into a test value by the build |
| wgpu-native and the wgpu crates it is built from, at release `v29.0.1.1`: the WebGPU library under the native targets. Fetched and built by the build, not kept here | https://github.com/gfx-rs/wgpu-native, Copyright (c) The gfx-rs developers | MIT or Apache 2.0, `wgpu-native/LICENSE.MIT` and `wgpu-native/LICENSE.APACHE` | Linked into the native libraries of `nedo-gpu` |
| Vulkan's C headers, at release `v1.4.372`. Fetched by the build, not kept here | https://github.com/KhronosGroup/Vulkan-Headers, Copyright 2015-2026 The Khronos Group Inc. | Apache 2.0 or MIT | The Vulkan backend of `nedo-gpu` is compiled against them |
| `bindings.rs`, generated from the headers of wgpu-native and of webgpu-headers | https://github.com/webgpu-native/webgpu-headers, Copyright (c) 2019, "WebGPU native" developers | BSD 3-Clause, `webgpu-headers/LICENSE` | `nedo-gpu/tools/wgpu-native/bindings.rs` |
| The recipe that builds wgpu-native without bindgen (`bindings-made-ahead.patch`) | https://github.com/isycat/ditto3D-renderer, `tools/wgpu-native` | AGPL 3.0, the same owner | `nedo-gpu/tools/wgpu-native/` |

The published weights were trained by their authors on data from HOOD, ContourCraft and VTO-Dataset. They publish the
weights themselves under Apache 2.0. The SMPL body model they also trained with has terms of its own on commercial use.
