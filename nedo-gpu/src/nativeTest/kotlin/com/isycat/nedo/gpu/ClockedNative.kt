package com.isycat.nedo.gpu

import com.isycat.nedo.gpu.wgpu.*
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.alloc
import kotlinx.cinterop.convert
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.value

internal actual fun clocked(gpu: Gpu, shown: Gpu): ClockedGpu? = when (gpu) {
    is NativeGpu -> ClockedNative(gpu, shown)
    is SizedByTheProcessor -> clocked(gpu.gpu, shown)
    else -> clockedElsewhere(gpu, shown)
}

/** The clock of a GPU used through wgpu. */
@OptIn(ExperimentalForeignApi::class)
private class ClockedNative(private val gpu: NativeGpu, shown: Gpu) : ClockedGpu(shown) {
    private val shares = LinkedHashMap<GpuProgram, Share>()
    private val tick = nedo_wgpuQueueGetTimestampPeriod(gpu.queue).toDouble()

    override var on = false

    override fun program(label: String, code: String, entry: String, slots: List<Slot>): GpuProgram =
        gpu.program(label, code, entry, slots).also { made -> shares.getOrPut(made) { Share(entry) } }

    override suspend fun costs(): List<Share> = shares.values.filter { it.runs > 0 }.sortedByDescending { it.time }

    override fun encoder(): GpuEncoder =
        if (on) Clocked(checkNotNull(nedo_wgpuDeviceCreateCommandEncoder(gpu.device, null))) else gpu.encoder()

    private inner class Clocked(private val encoder: WGPUCommandEncoder) : GpuEncoder {
        private val ran = ArrayList<Share>()
        private val clock: WGPUQuerySet = memScoped {
            val descriptor = alloc<WGPUQuerySetDescriptor>()
            descriptor.type = WGPUQueryType_Timestamp
            descriptor.count = MOST.convert()
            checkNotNull(nedo_wgpuDeviceCreateQuerySet(gpu.device, descriptor.ptr))
        }

        private fun pass(program: GpuProgram, bindings: GpuBindings, run: (WGPUComputePassEncoder) -> Unit) = memScoped {
            val index = 2 * ran.size
            check(index + 2 <= MOST) { "more runs than the clock has room for" }
            ran.add(shares.getValue(program))
            val times = alloc<WGPUPassTimestampWrites>()
            times.querySet = clock
            times.beginningOfPassWriteIndex = index.convert()
            times.endOfPassWriteIndex = (index + 1).convert()
            val descriptor = alloc<WGPUComputePassDescriptor>()
            descriptor.timestampWrites = times.ptr
            val open = checkNotNull(nedo_wgpuCommandEncoderBeginComputePass(encoder, descriptor.ptr))
            nedo_wgpuComputePassEncoderSetPipeline(open, (program as NativeProgram).pipeline)
            nedo_wgpuComputePassEncoderSetBindGroup(open, 0u, (bindings as NativeBindings).wgpu, 0u, null)
            run(open)
            nedo_wgpuComputePassEncoderEnd(open)
            nedo_wgpuComputePassEncoderRelease(open)
        }

        override fun run(program: GpuProgram, bindings: GpuBindings, groups: Int, rows: Int) {
            if (groups == 0) return
            pass(program, bindings) { nedo_wgpuComputePassEncoderDispatchWorkgroups(it, groups.convert(), rows.convert(), 1u) }
        }

        override fun run(program: GpuProgram, bindings: GpuBindings, counts: GpuBuffer, offset: Long): Unit = pass(program, bindings) {
            nedo_wgpuComputePassEncoderDispatchWorkgroupsIndirect(it, counts.wgpu, offset.convert())
        }

        override fun copy(from: GpuBuffer, to: GpuBuffer, bytes: Long, fromOffset: Long, toOffset: Long) {
            nedo_wgpuCommandEncoderCopyBufferToBuffer(
                encoder,
                from.wgpu,
                fromOffset.convert(),
                to.wgpu,
                toOffset.convert(),
                bytes.convert(),
            )
        }

        override fun submit(): Unit = memScoped {
            val size = 2L * Long.SIZE_BYTES * ran.size
            val descriptor = alloc<WGPUBufferDescriptor>()
            descriptor.size = size.convert()
            descriptor.usage = WGPUBufferUsage_QueryResolve or WGPUBufferUsage_CopySrc
            val times = NativeBuffer(checkNotNull(nedo_wgpuDeviceCreateBuffer(gpu.device, descriptor.ptr)), size)
            nedo_wgpuCommandEncoderResolveQuerySet(encoder, clock, 0u, (2 * ran.size).convert(), times.wgpu, 0u)
            val commands = checkNotNull(nedo_wgpuCommandEncoderFinish(encoder, null))
            nedo_wgpuQueueSubmit(gpu.queue, 1u, alloc<WGPUCommandBufferVar>().also { it.value = commands }.ptr)
            nedo_wgpuCommandBufferRelease(commands)
            nedo_wgpuCommandEncoderRelease(encoder)
            nedo_wgpuQuerySetRelease(clock)
            gpu.readInts(times, 4 * ran.size) { halves ->
                times.close()
                ran.forEachIndexed { index, share ->
                    val took = tick * (ticks(halves, 2 * index + 1) - ticks(halves, 2 * index))
                    share.runs++
                    share.time += took
                    if (took > IDLE) share.worked++
                }
            }
        }

        private fun ticks(halves: IntArray, index: Int): Long =
            (halves[2 * index].toLong() and UNSIGNED) or (halves[2 * index + 1].toLong() shl Int.SIZE_BITS)
    }

    private companion object {
        /** The most times one clock holds: two for each run. */
        const val MOST = 4096

        const val UNSIGNED = 0xffffffffL
    }
}
