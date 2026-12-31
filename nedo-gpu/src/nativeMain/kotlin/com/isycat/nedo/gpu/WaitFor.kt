package com.isycat.nedo.gpu

import kotlin.coroutines.Continuation
import kotlin.coroutines.EmptyCoroutineContext
import kotlin.coroutines.startCoroutine

/**
 * Runs [work] that waits for this GPU's answers, such as a simulation on it, and returns what it made: the
 * calling thread waits for the GPU each time the work does. For command lines and tests. An application that
 * draws calls [Gpu.poll] once a frame instead, and lets the work go on between frames.
 *
 * @throws Throwable whatever [work] throws.
 */
public fun <T> Gpu.waitFor(work: suspend () -> T): T {
    var outcome: Result<T>? = null
    work.startCoroutine(Continuation(EmptyCoroutineContext) { outcome = it })
    while (true) {
        outcome?.let { return it.getOrThrow() }
        poll(wait = true)
    }
}
