package com.isycat.nedo.gpu

import com.isycat.nedo.gpu.vulkan.*
import kotlinx.cinterop.COpaquePointer
import kotlinx.cinterop.COpaquePointerVar
import kotlinx.cinterop.alloc
import kotlinx.cinterop.convert
import kotlinx.cinterop.get
import kotlinx.cinterop.invoke
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.value

/** A buffer with memory of its own. [seen] is where the processor sees that memory, if it does. */
internal class VulkanBuffer(
    private val memory: VulkanMemory,
    val vk: VkBuffer,
    val held: VkDeviceMemory,
    override val bytes: Long,
    val seen: COpaquePointer?,
) : GpuBuffer {
    /** Frees the memory once the work handed over so far has run. */
    override fun close(): Unit = memory.retire { memory.free(this) }
}

/** Makes a device's buffers. [retire] puts freeing one off until the GPU has finished what it was handed. */
internal class VulkanMemory(
    private val device: VkDevice,
    private val calls: DeviceCalls,
    private val kinds: List<UInt>,
    val retire: (() -> Unit) -> Unit,
) {
    /** What any buffer may be used for besides: to say whether work is left out, where the device can do that. */
    private val conditions = if (calls.commands.onlyIf != null) VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT else 0u

    /** Where a buffer lives: with the GPU, or where the processor writes to or reads from it. */
    enum class Place(val wanted: UInt, val better: UInt) {
        GPU(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u),
        WRITTEN(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT or VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0u),
        READ(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT or VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT),
    }

    fun make(bytes: Long, place: Place, uniform: Boolean = false): VulkanBuffer = memScoped {
        require(bytes > 0 && bytes % 4 == 0L) { "a buffer holds a multiple of 4 bytes, not $bytes" }
        val info = alloc<VkBufferCreateInfo>()
        info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO
        info.size = bytes.convert()
        val use = if (uniform) {
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
        } else {
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT or VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT or conditions
        }
        info.usage = use or VK_BUFFER_USAGE_TRANSFER_SRC_BIT or VK_BUFFER_USAGE_TRANSFER_DST_BIT
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE
        val made = alloc<VkBufferVar>()
        calls.createBuffer(device, info.ptr, null, made.ptr).orFail("make a buffer of $bytes bytes")
        val needs = alloc<VkMemoryRequirements>()
        calls.requirements(device, made.value, needs.ptr)
        val allocation = alloc<VkMemoryAllocateInfo>()
        allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO
        allocation.allocationSize = needs.size
        allocation.memoryTypeIndex = kind(needs.memoryTypeBits, place).convert()
        val held = alloc<VkDeviceMemoryVar>()
        calls.allocate(device, allocation.ptr, null, held.ptr).orFail("find memory for $bytes bytes")
        calls.bind(device, made.value, held.value, 0u).orFail("give a buffer its memory")
        val seen = if (place == Place.GPU) {
            null
        } else {
            val at = alloc<COpaquePointerVar>()
            calls.map(device, held.value, 0u, VK_WHOLE_SIZE, 0u, at.ptr).orFail("let the processor see a buffer")
            at.value
        }
        VulkanBuffer(this@VulkanMemory, made.value!!, held.value!!, bytes, seen)
    }

    /** The first kind of memory that is among [allowed] and has what [place] wants. */
    private fun kind(allowed: UInt, place: Place): Int {
        fun with(flags: UInt) = kinds.indices.firstOrNull { allowed shr it and 1u == 1u && kinds[it] and flags == flags }
        return with(place.wanted or place.better) ?: with(place.wanted) ?: error("the GPU has no memory for $place")
    }

    fun free(buffer: VulkanBuffer) {
        calls.destroyBuffer(device, buffer.vk, null)
        calls.free(device, buffer.held, null)
    }
}
