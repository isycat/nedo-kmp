package com.isycat.nedo.gpu

import kotlin.coroutines.Continuation
import kotlin.coroutines.EmptyCoroutineContext
import kotlin.coroutines.startCoroutine
import kotlin.js.Promise

actual typealias GpuTestResult = TestPromise

actual fun gpuTest(body: suspend (Gpu) -> Unit): TestPromise = promise(body).unsafeCast()

private fun promise(body: suspend (Gpu) -> Unit): Promise<JsAny?> = Promise { resolve, reject ->
    val errors = ArrayList<String>()
    val fail: (String) -> Unit = { reject(jsError(it)) }
    openGpu(onError = { errors.add(it) }) { gpu ->
        if (gpu == null) {
            fail("this browser has no WebGPU: ${errors.joinToString()}")
        } else {
            body.startCoroutine(
                gpu,
                Continuation(EmptyCoroutineContext) { outcome ->
                    gpu.close()
                    // What WebGPU rejected comes first: a test that fails after it usually fails because of it.
                    val rejected = if (errors.isEmpty()) "" else "WebGPU rejected something: ${errors.joinToString()}\n"
                    val failure = outcome.exceptionOrNull()?.stackTraceToString().orEmpty()
                    if (rejected.isEmpty() && failure.isEmpty()) resolve(null) else fail(rejected + failure)
                },
            )
        }
    }
}

/** A JavaScript error, whose text the test runner shows. */
private fun jsError(text: String): JsAny = js("new Error(text)")

internal actual fun asked(name: String): String? = pageAsks(name)?.toString()

/** What the page that runs the tests has set on itself, if it has. */
private fun pageAsks(name: String): JsString? = js("globalThis[name] === undefined ? null : String(globalThis[name])")
