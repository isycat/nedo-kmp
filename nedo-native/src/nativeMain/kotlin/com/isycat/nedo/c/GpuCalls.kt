@file:OptIn(ExperimentalForeignApi::class, ExperimentalNativeApi::class)

package com.isycat.nedo.c

import com.isycat.nedo.gpu.Gpu
import com.isycat.nedo.gpu.GpuEncoder
import com.isycat.nedo.gpu.openGpu
import kotlinx.cinterop.ByteVar
import kotlinx.cinterop.COpaquePointer
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.ExperimentalForeignApi
import kotlin.concurrent.atomics.ExperimentalAtomicApi
import kotlin.experimental.ExperimentalNativeApi

/** Opens the fastest GPU, or with [onProcessor] not 0 the processor's stand-in. Null and no failure where there is none. */
@CName("nedo_gpu_open")
public fun gpuOpen(onProcessor: Int, failure: COpaquePointer?): COpaquePointer? = guarded(failure, null) {
    val opened = OpenGpu()
    var found: Gpu? = null
    openGpu(onProcessor != 0, opened::reject) { found = it }
    found?.let {
        opened.gpu = it
        handle(opened)
    }
}

/** Copies the GPU's name to [out], as much as [room] bytes hold. Returns whether it is the processor's stand-in: 1 or 0. */
@CName("nedo_gpu_name")
public fun gpuName(gpu: COpaquePointer?, out: CPointer<ByteVar>?, room: Int, failure: COpaquePointer?): Int = guarded(failure, 0) {
    val opened = gpu.held<OpenGpu>().gpu
    copyText(opened.name, checkNotNull(out), room)
    if (opened.onProcessor) 1 else 0
}

/** Lets what has arrived be told, having waited for the GPU if [wait] is not 0. Returns how many errors nedo_gpu_error has. */
@CName("nedo_gpu_poll")
public fun gpuPoll(gpu: COpaquePointer?, wait: Int, failure: COpaquePointer?): Int = guarded(failure, 0) {
    val opened = gpu.held<OpenGpu>()
    opened.gpu.poll(wait != 0)
    opened.waiting()
}

/** Takes the oldest thing WebGPU rejected, and copies as much of it to [out] as [room] bytes hold. */
@CName("nedo_gpu_error")
public fun gpuError(gpu: COpaquePointer?, out: CPointer<ByteVar>?, room: Int, failure: COpaquePointer?): Unit = guarded(failure, Unit) {
    copyText(gpu.held<OpenGpu>().takeError().orEmpty(), checkNotNull(out), room)
}

/** Closes the GPU once it has finished. Everything opened on it must have been closed. */
@CName("nedo_gpu_close")
public fun gpuClose(gpu: COpaquePointer?, failure: COpaquePointer?): Unit = guarded(failure, Unit) {
    gpu.held<OpenGpu>().gpu.close()
    gpu.release()
}

/** Begins to record work. The recording ends with nedo_encoder_submit, or with nedo_release where it is given up. */
@CName("nedo_encoder_open")
public fun encoderOpen(gpu: COpaquePointer?, failure: COpaquePointer?): COpaquePointer? = guarded(failure, null) {
    handle(gpu.held<OpenGpu>().gpu.encoder())
}

/** Hands what was recorded to the GPU. The encoder is gone afterwards. */
@CName("nedo_encoder_submit")
public fun encoderSubmit(encoder: COpaquePointer?, failure: COpaquePointer?): Unit = guarded(failure, Unit) {
    val recorded = encoder.held<GpuEncoder>()
    encoder.release()
    recorded.submit()
}

/** Closes what a handle stands for, be it a solver, a simulation, a simulator or a view, and lets go of it. */
@CName("nedo_release")
public fun release(handle: COpaquePointer?, failure: COpaquePointer?): Unit = guarded(failure, Unit) {
    val held = handle.held<Any>()
    handle.release()
    (held as? AutoCloseable)?.close()
}
