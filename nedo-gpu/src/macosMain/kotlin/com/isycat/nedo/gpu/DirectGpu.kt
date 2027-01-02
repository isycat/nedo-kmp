package com.isycat.nedo.gpu

/** Metal without wgpu in between is not written yet. */
internal actual fun directGpu(onProcessor: Boolean): Gpu? = null

/** Macs have no CUDA. */
internal actual fun nvidiaGpu(): Gpu? = null
