package com.isycat.nedo.gpu

internal actual fun proofGpu(): Gpu? = vulkanGpu(onProcessor = false) {
    when (it) {
        Ahead.ENCODE -> spirv(EncodeSpirv.base64)
        Ahead.UPDATE -> spirv(UpdateSpirv.base64)
        else -> it.words()
    }
}
