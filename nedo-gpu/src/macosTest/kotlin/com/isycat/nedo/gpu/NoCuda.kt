package com.isycat.nedo.gpu

/** CUDA is only for comparisons, which are made on Linux and Windows. */
internal actual fun cudaGpu(onProcessor: Boolean): Gpu? = null

internal actual fun clockedElsewhere(gpu: Gpu, shown: Gpu): ClockedGpu? = null
