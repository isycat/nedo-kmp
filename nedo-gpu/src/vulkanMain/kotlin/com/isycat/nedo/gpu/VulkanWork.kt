package com.isycat.nedo.gpu

import com.isycat.nedo.gpu.vulkan.*
import kotlinx.cinterop.COpaquePointer
import kotlinx.cinterop.alloc
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.convert
import kotlinx.cinterop.get
import kotlinx.cinterop.invoke
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.plus
import kotlinx.cinterop.ptr
import kotlinx.cinterop.reinterpret
import kotlinx.cinterop.set
import kotlinx.cinterop.value
import platform.posix.memcpy

/**
 * Hands work to a device's queue and knows when it has run. What the processor writes to a buffer is recorded beside
 * the solver's work and runs before whatever is handed over next.
 */
internal class VulkanWork(private val device: VkDevice, calls: DeviceCalls, family: UInt, kinds: List<UInt>) {
    val calls: CommandCalls = calls.commands
    val memory: VulkanMemory = VulkanMemory(device, calls, kinds, ::afterwards)

    /** What was handed over together: its commands, and what to do once they have run. */
    private class Batch(val fence: VkFence, val spent: List<VkCommandBuffer>, val after: ArrayList<() -> Unit>)

    private val running = ArrayDeque<Batch>()
    private val idle = ArrayList<VkCommandBuffer>()
    private val idleFences = ArrayList<VkFence>()
    private var after = ArrayList<() -> Unit>()
    private var writes: VkCommandBuffer? = null
    private var stage: VulkanBuffer? = null
    private var staged = 0L

    private val queue: VkQueue = memScoped {
        val made = alloc<VkQueueVar>()
        calls.queue(device, family, 0u, made.ptr)
        made.value!!
    }

    private val pool: VkCommandPool = memScoped {
        val info = alloc<VkCommandPoolCreateInfo>()
        info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO
        info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT
        info.queueFamilyIndex = family
        val made = alloc<VkCommandPoolVar>()
        this@VulkanWork.calls.createPool(device, info.ptr, null, made.ptr).orFail("make room for commands")
        made.value!!
    }

    /** Runs [act] once everything recorded or handed over so far has run. */
    fun afterwards(act: () -> Unit) {
        val last = running.lastOrNull()
        when {
            writes != null -> after.add(act)
            last != null -> last.after.add(act)
            else -> act()
        }
    }

    /** New commands, open for recording, that wait for all that comes before them. Only those to be handed over [again] may be so, also while they still run. */
    fun commands(again: Boolean = false): VkCommandBuffer = memScoped {
        val commands = idle.removeLastOrNull() ?: run {
            val info = alloc<VkCommandBufferAllocateInfo>()
            info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO
            info.commandPool = pool
            info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY
            info.commandBufferCount = 1u
            val made = alloc<VkCommandBufferVar>()
            calls.allocate(device, info.ptr, made.ptr).orFail("make commands")
            made.value!!
        }
        val info = alloc<VkCommandBufferBeginInfo>()
        info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
        info.flags = if (again) VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT else VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
        calls.begin(commands, info.ptr).orFail("begin commands")
        barrier(commands)
        commands
    }

    /**
     * Makes what programs do in [commands] from here on wait for, and see, what came [before], and with [also] what else
     * uses a buffer. A GPU idles longer the more there is that has to see it, so a barrier names no more than it must.
     */
    fun barrier(commands: VkCommandBuffer, before: Set<Use> = ANY, also: Set<Use> = ANY): Unit = memScoped {
        val memory = alloc<VkMemoryBarrier>()
        memory.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER
        memory.srcAccessMask = (before + Use.PROGRAM).fold(0u) { all, use -> all or use.writes }
        memory.dstAccessMask = (also + Use.PROGRAM).fold(0u) { all, use -> all or use.reads or use.writes }
        val first = (before + Use.PROGRAM).fold(0u) { all, use -> all or use.stage }
        val then = (also + Use.PROGRAM).fold(0u) { all, use -> all or use.stage }
        calls.barrier(commands, first, then, 0u, 1u, memory.ptr, 0u, null, 0u, null)
    }

    /** What uses a buffer: the stage of the GPU that does, and how Vulkan names what it reads and writes. */
    enum class Use(val stage: UInt, val reads: UInt, val writes: UInt) {
        PROGRAM(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT or VK_ACCESS_UNIFORM_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT),
        COUNTS(VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT, 0u),
        COPY(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT),
        CONDITION(VK_PIPELINE_STAGE_CONDITIONAL_RENDERING_BIT_EXT, VK_ACCESS_CONDITIONAL_RENDERING_READ_BIT_EXT, 0u),
        PROCESSOR(VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT, 0u),
    }

    private fun writing(): VkCommandBuffer = writes?.also { barrier(it) } ?: commands().also { writes = it }

    /** Fills [buffer] with zeros, which is how a program first finds it. */
    fun clear(buffer: VulkanBuffer): Unit = calls.fill(writing(), buffer.vk, 0u, VK_WHOLE_SIZE, 0u)

    fun write(buffer: VulkanBuffer, offset: Long, data: COpaquePointer, bytes: Long) {
        require(offset + bytes <= buffer.bytes) { "writes past the end of a buffer of ${buffer.bytes} bytes" }
        val commands = writing()
        val stage = stage?.takeIf { staged + bytes <= it.bytes } ?: run {
            stage?.close()
            staged = 0
            memory.make(maxOf(bytes, STAGE), VulkanMemory.Place.WRITTEN).also { stage = it }
        }
        memcpy(stage.seen!!.reinterpret<kotlinx.cinterop.ByteVar>() + staged, data, bytes.convert())
        copy(commands, stage, buffer, bytes, staged, offset)
        staged += bytes
    }

    fun copy(commands: VkCommandBuffer, from: VulkanBuffer, to: VulkanBuffer, bytes: Long, fromOffset: Long, toOffset: Long): Unit =
        memScoped {
            val region = alloc<VkBufferCopy>()
            region.srcOffset = fromOffset.convert()
            region.dstOffset = toOffset.convert()
            region.size = bytes.convert()
            calls.copy(commands, from.vk, to.vk, 1u, region.ptr)
        }

    /** Makes room of [commands] that are not handed over any more, once they have run. */
    fun drop(commands: VkCommandBuffer): Unit = afterwards { idle.add(commands) }

    /**
     * Hands [commands] over, behind what was written before now. [then] is called from [poll] once they have run. Those handed over [again] were
     * ended before and stay as they are, until [drop].
     */
    fun submit(commands: VkCommandBuffer, again: Boolean = false, then: (() -> Unit)? = null): Unit = memScoped {
        if (!again) calls.end(commands).orFail("finish commands")
        val before = writes?.also { calls.end(it).orFail("finish what was written") }
        writes = null
        val all = listOfNotNull(before, commands)
        val fence = idleFences.removeLastOrNull() ?: run {
            val info = alloc<VkFenceCreateInfo>()
            info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO
            val made = alloc<VkFenceVar>()
            calls.createFence(device, info.ptr, null, made.ptr).orFail("make a fence")
            made.value!!
        }
        val array = allocArray<VkCommandBufferVar>(all.size)
        all.forEachIndexed { index, one -> array[index] = one }
        val info = alloc<VkSubmitInfo>()
        info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO
        info.commandBufferCount = all.size.convert()
        info.pCommandBuffers = array
        calls.submit(queue, 1u, info.ptr, fence).orFail("hand work to the GPU")
        val batch = Batch(fence, if (again) listOfNotNull(before) else all, after)
        after = ArrayList()
        then?.let { batch.after.add(it) }
        running.addLast(batch)
        // What has run by now makes room, but only a poll reports reads back.
    }

    /** Does what waits for work that has run. With [wait] that is all the work handed over before now. */
    fun poll(wait: Boolean) {
        var waiting = if (wait) running.size else 0
        while (running.isNotEmpty() && (waiting > 0 || calls.fenceStatus(device, running.first().fence) == VK_SUCCESS)) {
            val batch = running.first()
            memScoped {
                val fence = alloc<VkFenceVar>().also { it.value = batch.fence }
                if (waiting > 0) calls.waitForFences(device, 1u, fence.ptr, VK_TRUE.convert(), ULong.MAX_VALUE).orFail("wait for the GPU")
                calls.resetFences(device, 1u, fence.ptr).orFail("reset a fence")
            }
            running.removeFirst()
            waiting--
            idle.addAll(batch.spent)
            idleFences.add(batch.fence)
            batch.after.forEach { it() }
        }
    }

    fun close() {
        writes?.let { submit(commands()) }
        while (running.isNotEmpty()) poll(wait = true)
        stage?.close()
        idleFences.forEach { calls.destroyFence(device, it, null) }
        calls.destroyPool(device, pool, null)
    }

    private companion object {
        /** What commands may have to wait for that were handed over before, and what may come in them. */
        val ANY = setOf(Use.COPY, Use.COUNTS)

        /** Bytes the processor's writes are gathered in. */
        const val STAGE = 1L shl 22
    }
}
