package com.isycat.nedo.gpu

import kotlin.coroutines.resume
import kotlin.coroutines.suspendCoroutine
import kotlin.js.Promise

internal actual fun clocked(gpu: Gpu, shown: Gpu): ClockedGpu? = if (pageHasClock()) ClockedWeb(shown) else null

/** Leaves the clock to the page, where a profiler may be in front of its scripts. */
private class ClockedWeb(shown: Gpu) : ClockedGpu(shown) {
    override var on: Boolean = false
        set(value) {
            field = value
            setClock(value)
        }

    override suspend fun costs(): List<Share> {
        val names = suspendCoroutine { waiting ->
            settled().then<JsAny?> {
                waiting.resume(programs().toString())
                null
            }
        }
        return names.split(' ').filter { it.isNotEmpty() }.map { name ->
            Share(name.substringAfterLast(':')).also {
                it.runs = runsOf(name).toInt()
                it.worked = it.runs
                it.time = timeOf(name)
            }
        }.sortedByDescending { it.time }
    }
}

private fun pageHasClock(): Boolean = js("Boolean(globalThis.__gpu?.clock)")

private fun setClock(on: Boolean): Unit = js("{ globalThis.__profile = on; }")

private fun settled(): Promise<JsAny?> = js("globalThis.__gpu.settle()")

/** The names of the programs that ran, with spaces between them. */
private fun programs(): JsString = js("Object.keys(globalThis.__gpu.costs).join(' ')")

private fun runsOf(name: String): Double = js("globalThis.__gpu.costs[name].runs")

/** In nanoseconds. */
private fun timeOf(name: String): Double = js("1e6 * globalThis.__gpu.costs[name].ms")
