// WebGPU as the library's own copy of wgpu-native names it. The names header is made by the build.
#include "nedo_wgpu_names.h"
#include "webgpu.h"
#include "wgpu.h"

// Added to wgpu-native by tools/wgpu-native/additions.patch: how a subgroup can multiply 16 by 16 matrices of 16-bit
// floats together, 1 with sums in 16 bits, 2 with sums in 32, 3 either way, 0 not at all.
uint32_t wgpuAdapterMatrixCores(WGPUAdapter adapter);

// Added likewise: how many invocations run in step, where that is known beforehand and they can hand each other numbers
// directly, or 0.
uint32_t wgpuAdapterTeam(WGPUAdapter adapter);

// Added likewise: whether the library's programs made ahead of time run on the adapter. A device made with cooperative
// matrices can then take them.
WGPUBool wgpuAdapterKeepsProducts(WGPUAdapter adapter);

// Added likewise, where wgpu has Vulkan: turns WGSL into SPIR-V, and gives `take` its words, or none and what is wrong
// with the program.
void wgpuSpirv(
    const char *code, size_t length, void (*take)(const uint32_t *words, size_t count, const char *said, size_t length, void *user),
    void *user
);
