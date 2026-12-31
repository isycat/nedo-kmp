# wgpu-native, as the library builds it

`wgpuSource` in `nedo-gpu/build.gradle.kts` fetches wgpu-native at the release in `gradle/libs.versions.toml` and applies
what is here. The recipe is the one ditto3D-renderer uses, at the same release.

- `bindings.rs`: the Rust bindings to `wgpu.h`, made ahead, so that no building machine needs libclang or a macOS SDK.
  They fit every 64-bit target but MSVC's, and their layout tests check them as they compile.
- `bindings-made-ahead.patch`: makes the build script copy those bindings, and builds only the static library.
- `additions.patch`: three functions more. `wgpuAdapterMatrixCores` says which matrix multiplications the GPU has cores
  for, and devices may then use them: wgpu calls them experimental and wgpu-native 29 has no way to ask for them.
  `wgpuAdapterKeepsProducts` says whether `VK_NV_cooperative_matrix2` has what the library's programs made ahead of time
  need, and a device made with matrix cores then opens with it, which wgpu does not know of.
  `wgpuSpirv` turns WGSL into the SPIR-V that the library's own Vulkan backend runs.

After changing the release, make the bindings again: in an unpatched checkout on Linux with libclang, run
`cargo check --release --lib` and copy `target/release/build/wgpu-native-*/out/bindings.rs` here.

Every symbol of the built library is given the prefix `nedo_`, WebGPU's own functions included (`BuildWgpu` in
`buildSrc`). The library owns its GPU device and must link beside any other copy of wgpu-native in the same program,
such as ditto3D-renderer's.
