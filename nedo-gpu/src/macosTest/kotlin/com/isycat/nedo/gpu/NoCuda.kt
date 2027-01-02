package com.isycat.nedo.gpu

/** CUDA is only for comparisons, which are made on Linux and Windows. */
internal actual fun testedCuda(onProcessor: Boolean): Gpu? = null

internal actual fun proofGpu(): Gpu? = null

internal actual fun replays(gpu: Gpu): String? = null

internal actual fun clockedElsewhere(gpu: Gpu, shown: Gpu): ClockedGpu? = null
