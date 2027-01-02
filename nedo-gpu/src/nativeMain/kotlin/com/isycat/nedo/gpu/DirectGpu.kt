package com.isycat.nedo.gpu

/**
 * The GPU through its own graphics API, without wgpu in between, or null where this machine or this library has no
 * such way to it. [onProcessor] is as [openGpu] has it.
 */
internal expect fun directGpu(onProcessor: Boolean): Gpu?

/** An NVIDIA card through CUDA, or null where there is none or it or its driver is too old. */
internal expect fun nvidiaGpu(): Gpu?
