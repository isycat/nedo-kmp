package com.isycat.nedo.gpu

import com.isycat.nedo.gpu.vulkan.*
import com.isycat.nedo.gpu.wgpu.nedo_wgpuSpirv
import kotlinx.cinterop.StableRef
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.alloc
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.asStableRef
import kotlinx.cinterop.convert
import kotlinx.cinterop.cstr
import kotlinx.cinterop.get
import kotlinx.cinterop.invoke
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.readBytes
import kotlinx.cinterop.reinterpret
import kotlinx.cinterop.staticCFunction
import kotlinx.cinterop.usePinned
import kotlinx.cinterop.value

internal class VulkanProgram(
    val pipeline: VkPipeline,
    val layout: VkPipelineLayout,
    val set: VkDescriptorSetLayout,
    val slots: List<Slot>,
) : GpuProgram

/**
 * Makes a device's programs, and the sets of buffers they run on.
 *
 * @param pins whether a program has to say how large its subgroups are. Those of WGSL that use them want [team] invocations.
 * @param words gives the programs made ahead of time.
 */
internal class VulkanPrograms(
    private val device: VkDevice,
    private val calls: DeviceCalls,
    private val pins: Boolean,
    private val team: Int,
    private val words: (Ahead) -> IntArray,
) {
    fun compile(label: String, code: String, entry: String, slots: List<Slot>): VulkanProgram = memScoped {
        val parts = allocArray<VkDescriptorSetLayoutBinding>(slots.size)
        slots.forEachIndexed { index, slot ->
            parts[index].binding = index.convert()
            parts[index].descriptorType = slot.kind
            parts[index].descriptorCount = 1u
            parts[index].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT
        }
        val setInfo = alloc<VkDescriptorSetLayoutCreateInfo>()
        setInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO
        setInfo.bindingCount = slots.size.convert()
        setInfo.pBindings = parts
        val set = alloc<VkDescriptorSetLayoutVar>()
        calls.createSetLayout(device, setInfo.ptr, null, set.ptr).orFail("lay out the buffers of $label")
        val layoutInfo = alloc<VkPipelineLayoutCreateInfo>()
        layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO
        layoutInfo.setLayoutCount = 1u
        layoutInfo.pSetLayouts = set.ptr
        val layout = alloc<VkPipelineLayoutVar>()
        calls.createLayout(device, layoutInfo.ptr, null, layout.ptr).orFail("lay out $label")
        val ahead = Ahead.of(code)
        val shader = shader(label, ahead?.let(words) ?: spirv(label, code))
        val info = alloc<VkComputePipelineCreateInfo>()
        info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO
        info.layout = layout.value
        info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT
        info.stage.module = shader
        info.stage.pName = (if (ahead == null) entry else "main").cstr.ptr
        val lanes = ahead?.products?.lanes ?: team.takeIf { "subgroup_invocation_id" in code || "coop_mat" in code }
        if (pins && lanes != null) {
            val size = alloc<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo>()
            size.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO
            size.requiredSubgroupSize = lanes.convert()
            info.stage.pNext = size.ptr
            info.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT
        }
        val pipeline = alloc<VkPipelineVar>()
        calls.createPipelines(device, null, 1u, info.ptr, null, pipeline.ptr).orFail("compile $label")
        calls.destroyShader(device, shader, null)
        VulkanProgram(pipeline.value!!, layout.value!!, set.value!!, slots)
    }

    private fun shader(label: String, words: IntArray): VkShaderModule = memScoped {
        words.usePinned { pinned ->
            val info = alloc<VkShaderModuleCreateInfo>()
            info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO
            info.codeSize = (4L * words.size).convert()
            info.pCode = pinned.addressOf(0).reinterpret()
            val made = alloc<VkShaderModuleVar>()
            calls.createShader(device, info.ptr, null, made.ptr).orFail("take in $label")
            made.value!!
        }
    }

    /** What naga made of a program, or why it did not. */
    private class Made(var words: IntArray = IntArray(0), var said: String = "")

    private fun spirv(label: String, code: String): IntArray {
        val made = Made()
        val reference = StableRef.create(made)
        val text = code.encodeToByteArray()
        nedo_wgpuSpirv(
            code,
            text.size.convert(),
            staticCFunction { words, count, said, length, user ->
                val into = user!!.asStableRef<Made>().get()
                if (words != null) into.words = IntArray(count.toInt()) { words[it].toInt() }
                if (said != null) into.said = said.readBytes(length.toInt()).decodeToString()
            },
            reference.asCPointer(),
        )
        reference.dispose()
        check(made.words.isNotEmpty()) { "The GPU rejected the program $label: ${made.said}" }
        return made.words
    }

    /** The set of [buffers] for [program], and how to free it. */
    fun bind(program: VulkanProgram, buffers: List<VulkanBuffer>): Pair<VkDescriptorSet, () -> Unit> = memScoped {
        val sizes = allocArray<VkDescriptorPoolSize>(2)
        val uniforms = program.slots.count { it == Slot.UNIFORM }
        val counts = listOf(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER to uniforms, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER to buffers.size - uniforms)
            .filter { it.second > 0 }
        counts.forEachIndexed { index, (kind, count) ->
            sizes[index].type = kind
            sizes[index].descriptorCount = count.convert()
        }
        val poolInfo = alloc<VkDescriptorPoolCreateInfo>()
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO
        poolInfo.maxSets = 1u
        poolInfo.poolSizeCount = counts.size.convert()
        poolInfo.pPoolSizes = sizes
        val pool = alloc<VkDescriptorPoolVar>()
        calls.createSets(device, poolInfo.ptr, null, pool.ptr).orFail("make room for a set of buffers")
        val info = alloc<VkDescriptorSetAllocateInfo>()
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO
        info.descriptorPool = pool.value
        info.descriptorSetCount = 1u
        info.pSetLayouts = alloc<VkDescriptorSetLayoutVar>().also { it.value = program.set }.ptr
        val set = alloc<VkDescriptorSetVar>()
        calls.allocateSets(device, info.ptr, set.ptr).orFail("make a set of buffers")
        val places = allocArray<VkDescriptorBufferInfo>(buffers.size)
        val writes = allocArray<VkWriteDescriptorSet>(buffers.size)
        buffers.forEachIndexed { index, buffer ->
            places[index].buffer = buffer.vk
            places[index].range = VK_WHOLE_SIZE
            writes[index].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET
            writes[index].dstSet = set.value
            writes[index].dstBinding = index.convert()
            writes[index].descriptorCount = 1u
            writes[index].descriptorType = program.slots[index].kind
            writes[index].pBufferInfo = places[index].ptr
        }
        calls.updateSets(device, buffers.size.convert(), writes, 0u, null)
        val made = pool.value
        set.value!! to { calls.destroySets(device, made, null) }
    }

    private val Slot.kind
        get() = if (this == Slot.UNIFORM) VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER else VK_DESCRIPTOR_TYPE_STORAGE_BUFFER

    fun close(programs: Collection<VulkanProgram>) {
        for (program in programs) {
            calls.destroyPipeline(device, program.pipeline, null)
            calls.destroyLayout(device, program.layout, null)
            calls.destroySetLayout(device, program.set, null)
        }
    }
}
