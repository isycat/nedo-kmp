package com.isycat.nedo.gpu

/** What a test that uses the GPU returns: nothing on a desktop, a promise the test runner waits for in a browser. */
expect class GpuTestResult

/**
 * Runs [body] with a GPU, on the processor's stand-in where the machine has no other, and fails the test if WebGPU
 * rejected anything or there is nothing to compute with at all.
 */
expect fun gpuTest(body: suspend (Gpu) -> Unit): GpuTestResult

/** What whoever runs the tests asks for by the name [name]: the environment on a desktop, the page in a browser. */
internal expect fun asked(name: String): String?
