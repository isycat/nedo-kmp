package com.isycat.nedo.gpu

import kotlin.test.assertEquals
import kotlin.test.assertNotNull

/** As the tests of nedo-gpu have it on a desktop. */
typealias GpuTestResult = Unit

/** Runs [body] with a GPU, or the processor's stand-in for one, and fails if WebGPU rejected anything. */
fun gpuTest(body: suspend (Gpu) -> Unit) {
    val errors = ArrayList<String>()
    var opened: Gpu? = null
    openGpu(onError = {
        println("WebGPU: $it")
        errors.add(it)
    }) { opened = it }
    val gpu = assertNotNull(opened, "this machine has no Vulkan or Metal, not even on the processor")
    gpu.use { it.waitFor { body(it) } }
    assertEquals(emptyList(), errors, "WebGPU rejected something")
}
