package com.isycat.nedo.gpu

import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.toKString
import platform.posix.fclose
import platform.posix.fopen
import platform.posix.fputs
import platform.posix.getenv
import kotlin.coroutines.Continuation
import kotlin.coroutines.EmptyCoroutineContext
import kotlin.coroutines.startCoroutine
import kotlin.test.assertEquals
import kotlin.test.assertNotNull

actual typealias GpuTestResult = Unit

@OptIn(ExperimentalForeignApi::class)
internal actual fun asked(name: String): String? = getenv(name)?.toKString()?.takeIf { it.isNotEmpty() }

actual fun gpuTest(body: suspend (Gpu) -> Unit) {
    val errors = ArrayList<String>()
    // The same tests check the other ways to the GPU, when the environment asks for them.
    var opened = when (asked("NEDO_GPU")) {
        "direct" -> directGpu(onProcessor = false)
        "cuda" -> checkNotNull(cudaGpu(onProcessor = false)) { "no CUDA here" }
        "cuda-on-processor" -> cudaGpu(onProcessor = true)
        else -> null
    }
    if (opened == null) {
        openGpu(onError = {
            println("WebGPU: $it")
            errors.add(it)
        }) { opened = it }
    }
    val gpu = assertNotNull(opened, "this machine has no Vulkan or Metal, not even on the processor")
    var outcome: Result<Unit>? = null
    val sized = if (asked("NEDO_SIZES") == "processor") SizedByTheProcessor(gpu) else gpu
    val shown = asked("NEDO_WRITE_PROGRAMS")?.let { Written(sized, it) } ?: sized
    body.startCoroutine(shown, Continuation(EmptyCoroutineContext) { outcome = it })
    while (outcome == null) gpu.poll(wait = true)
    gpu.close()
    outcome?.getOrThrow()
    assertEquals(emptyList(), errors, "WebGPU rejected something")
}

/**
 * The solver's programs through CUDA, or null where this machine has none. With [onProcessor] the processor runs the
 * programs written for CUDA, which checks them without a card.
 */
internal expect fun cudaGpu(onProcessor: Boolean): Gpu?

/** [gpu] with its clock read, if it is one of [cudaGpu] or Vulkan used directly, and this machine's tests know how. */
internal expect fun clockedElsewhere(gpu: Gpu, shown: Gpu): ClockedGpu?

/** [gpu] as a browser has it, where the processor sizes all work, floats cannot be added atomically and there may be no subgroups. The tests check it with `NEDO_SIZES=processor`. */
internal class SizedByTheProcessor(val gpu: Gpu) : Gpu by gpu {
    override val sizesItsOwnWork: Boolean = false
    override val addsFloats: Boolean = false
    override val buffersAtOnce: Int = minOf(gpu.buffersAtOnce, BROWSER_BUFFERS)
    override val team: Int = 0

    private companion object {
        /** What Chrome gives a program. */
        const val BROWSER_BUFFERS = 10
    }
}

/** [gpu] with the text of every program it is given left in [folder], for checkers that no GPU has. */
private class Written(private val gpu: Gpu, private val folder: String) : Gpu by gpu {
    private var count = 0

    override fun program(label: String, code: String, entry: String, slots: List<Slot>): GpuProgram {
        val file = checkNotNull(fopen("$folder/$entry-${count++}.wgsl", "w")) { "$folder can not be written to" }
        fputs(code, file)
        fclose(file)
        return gpu.program(label, code, entry, slots)
    }
}
