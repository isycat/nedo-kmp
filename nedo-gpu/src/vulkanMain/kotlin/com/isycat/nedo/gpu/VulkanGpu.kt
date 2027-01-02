package com.isycat.nedo.gpu

import com.isycat.nedo.gpu.vulkan.*
import kotlinx.cinterop.COpaquePointer
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.alloc
import kotlinx.cinterop.convert
import kotlinx.cinterop.get
import kotlinx.cinterop.invoke
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.usePinned
import kotlinx.cinterop.value
import platform.posix.memcpy

/** Vulkan used directly. Programs come as WGSL all the same, and naga, which wgpu brings along, makes them SPIR-V. */
internal class VulkanGpu(
    val device: VkDevice,
    val calls: DeviceCalls,
    val work: VulkanWork,
    card: Card,
    /** Nanoseconds between two counts of the device's clock. */
    val tick: Float,
    words: (Ahead) -> IntArray,
    private val closeInstance: () -> Unit,
) : Gpu {
    override val name: String = card.name
    override val onProcessor: Boolean = card.onProcessor
    override val largestBuffer: Long = card.room.largestBuffer
    override val halves: Boolean = card.halves
    override val matrixCores: Set<Int> = card.matrixCores
    override val workgroupMemory: Int = card.room.workgroupMemory
    override val addsFloats: Boolean = card.addsFloats
    override val team: Int = card.team
    override val multiplies: Set<Products> = card.multiplies
    override val buffersAtOnce: Int = card.room.buffersAtOnce
    override val leavesOut: Boolean = calls.commands.onlyIf != null
    private val replay = VulkanReplay(work)
    private val programs = ProgramCache<VulkanProgram>()
    private val makers = VulkanPrograms(device, calls, card.pins, card.team, words)

    override fun buffer(label: String, bytes: Long, uniform: Boolean): GpuBuffer =
        work.memory.make(bytes, VulkanMemory.Place.GPU, uniform).also { work.clear(it) }

    override fun write(buffer: GpuBuffer, data: FloatArray, count: Int, offset: Long) {
        if (count > 0) data.usePinned { work.write(buffer as VulkanBuffer, offset, it.addressOf(0), 4L * count) }
    }

    override fun write(buffer: GpuBuffer, data: IntArray, count: Int, offset: Long) {
        if (count > 0) data.usePinned { work.write(buffer as VulkanBuffer, offset, it.addressOf(0), 4L * count) }
    }

    override fun program(label: String, code: String, entry: String, slots: List<Slot>): GpuProgram =
        programs.get(code, entry, slots) { makers.compile(label, code, entry, slots) }

    override fun bindings(program: GpuProgram, buffers: List<GpuBuffer>): GpuBindings {
        program as VulkanProgram
        require(buffers.size == program.slots.size) {
            "the program has ${program.slots.size} slots and was given ${buffers.size} buffers"
        }
        val (set, free) = makers.bind(program, buffers.map { it as VulkanBuffer })
        return VulkanBindings(set, buffers, program.slots) { work.afterwards(free) }
    }

    override fun encoder(): GpuEncoder = replay.encoder()

    override fun read(buffer: GpuBuffer, count: Int, offset: Long, done: (FloatArray) -> Unit) {
        readBytes(buffer, 4L * count, offset) { seen ->
            done(FloatArray(count).also { numbers -> numbers.usePinned { memcpy(it.addressOf(0), seen, (4L * count).convert()) } })
        }
    }

    override fun readInts(buffer: GpuBuffer, count: Int, offset: Long, done: (IntArray) -> Unit) {
        readBytes(buffer, 4L * count, offset) { seen ->
            done(IntArray(count).also { numbers -> numbers.usePinned { memcpy(it.addressOf(0), seen, (4L * count).convert()) } })
        }
    }

    private fun readBytes(buffer: GpuBuffer, bytes: Long, offset: Long, take: (COpaquePointer) -> Unit) {
        require(bytes > 0 && offset + bytes <= buffer.bytes) { "reads past the end of a buffer of ${buffer.bytes} bytes" }
        val copy = work.memory.make(bytes, VulkanMemory.Place.READ)
        val commands = work.commands()
        work.copy(commands, buffer as VulkanBuffer, copy, bytes, offset, 0)
        work.barrier(commands, setOf(VulkanWork.Use.COPY), setOf(VulkanWork.Use.PROCESSOR))
        work.submit(commands) {
            take(copy.seen!!)
            work.memory.free(copy)
        }
    }

    override fun poll(wait: Boolean): Unit = work.poll(wait)

    override fun close() {
        work.close()
        makers.close(programs.all())
        calls.destroyDevice(device, null)
        closeInstance()
    }
}

/** A set of buffers as [slots] says a program uses them. */
internal class VulkanBindings(val set: VkDescriptorSet, buffers: List<GpuBuffer>, slots: List<Slot>, private val free: () -> Unit) :
    GpuBindings {
    val written: List<GpuBuffer> = buffers.filterIndexed { index, _ -> slots[index] == Slot.WRITE }
    val read: List<GpuBuffer> = buffers.filterIndexed { index, _ -> slots[index] != Slot.WRITE }

    override fun close(): Unit = free()
}

/**
 * Records work straight into Vulkan's commands. A run waits for those before it only where it uses what one of them
 * writes, or writes what one of them uses.
 */
internal class VulkanEncoder(private val work: VulkanWork, val commands: VkCommandBuffer = work.commands()) : GpuEncoder {
    private val calls = work.calls

    /** What has been written and read since the last barrier, and by what else than programs. */
    private val written = HashSet<GpuBuffer>()
    private val read = HashSet<GpuBuffer>()
    private val since = HashSet<VulkanWork.Use>()

    /** What copies, and counts of workgroups, have not waited for yet: what was written, and for copies what programs read. */
    private val unseen =
        listOf(VulkanWork.Use.COPY, VulkanWork.Use.COUNTS, VulkanWork.Use.CONDITION).associateWith { HashSet<GpuBuffer>() }

    /** Whether what is recorded now may be left out. */
    private var maybe = false

    override fun run(program: GpuProgram, bindings: GpuBindings, groups: Int, rows: Int) {
        if (groups == 0 || rows == 0) return
        prepare(program as VulkanProgram, bindings as VulkanBindings, null)
        calls.dispatch(commands, groups.convert(), rows.convert(), 1u)
    }

    override fun run(program: GpuProgram, bindings: GpuBindings, counts: GpuBuffer, offset: Long) {
        prepare(program as VulkanProgram, bindings as VulkanBindings, counts)
        calls.dispatchIndirect(commands, (counts as VulkanBuffer).vk, offset.convert())
    }

    private fun prepare(program: VulkanProgram, bindings: VulkanBindings, counts: GpuBuffer?): Unit = memScoped {
        val counted = counts != null && counts in unseen.getValue(VulkanWork.Use.COUNTS)
        uses(bindings.read + listOfNotNull(counts), bindings.written, if (counted) VulkanWork.Use.COUNTS else null)
        if (counts != null) since.add(VulkanWork.Use.COUNTS)
        unseen.getValue(VulkanWork.Use.COPY).addAll(bindings.read)
        calls.pipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, program.pipeline)
        val set = alloc<VkDescriptorSetVar>().also { it.value = bindings.set }
        calls.sets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, program.layout, 0u, 1u, set.ptr, 0u, null)
    }

    /**
     * Waits for earlier work if what comes next, which reads [reads] and writes [writes], must. [by] is what else than a
     * program uses something then that it has not seen.
     */
    private fun uses(reads: List<GpuBuffer>, writes: List<GpuBuffer>, by: VulkanWork.Use?) {
        val must = (reads + writes).any { it in written } || writes.any { it in read }
        if (by != null || must) {
            work.barrier(commands, since, setOfNotNull(by))
            unseen[by]?.clear()
            since.clear()
            written.clear()
            read.clear()
        }
        read.addAll(reads)
        written.addAll(writes)
        unseen.values.forEach { it.addAll(writes) }
    }

    override fun copy(from: GpuBuffer, to: GpuBuffer, bytes: Long, fromOffset: Long, toOffset: Long) {
        val unseen = unseen.getValue(VulkanWork.Use.COPY)
        val waits = from in unseen || to in unseen
        uses(listOf(from), listOf(to), if (waits) VulkanWork.Use.COPY else null)
        since.add(VulkanWork.Use.COPY)
        work.copy(commands, from as VulkanBuffer, to as VulkanBuffer, bytes, fromOffset, toOffset)
    }

    /**
     * Work within the work is left out by itself: the outer condition ends where the inner one begins, since Vulkan has no
     * two at once. Nothing may be recorded in between but what does nothing by itself, and copies are never left out.
     */
    override fun onlyIf(flag: GpuBuffer, offset: Long, work: () -> Unit) {
        val begin = calls.onlyIf ?: return work()
        always()
        uses(listOf(flag), emptyList(), VulkanWork.Use.CONDITION.takeIf { flag in unseen.getValue(it) })
        since.add(VulkanWork.Use.CONDITION)
        memScoped {
            val info = alloc<VkConditionalRenderingBeginInfoEXT>()
            info.sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT
            info.buffer = (flag as VulkanBuffer).vk
            info.offset = offset.convert()
            begin(commands, info.ptr)
        }
        maybe = true
        work()
        always()
    }

    private fun always() {
        if (maybe) checkNotNull(calls.always)(commands)
        maybe = false
    }

    override fun submit(): Unit = work.submit(commands)
}
