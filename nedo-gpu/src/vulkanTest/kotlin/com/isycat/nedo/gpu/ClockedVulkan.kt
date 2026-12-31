package com.isycat.nedo.gpu

import com.isycat.nedo.gpu.vulkan.PFN_vkCmdResetQueryPool
import com.isycat.nedo.gpu.vulkan.PFN_vkCmdWriteTimestamp
import com.isycat.nedo.gpu.vulkan.PFN_vkCreateQueryPool
import com.isycat.nedo.gpu.vulkan.PFN_vkDestroyQueryPool
import com.isycat.nedo.gpu.vulkan.PFN_vkGetQueryPoolResults
import com.isycat.nedo.gpu.vulkan.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
import com.isycat.nedo.gpu.vulkan.VK_QUERY_RESULT_64_BIT
import com.isycat.nedo.gpu.vulkan.VK_QUERY_TYPE_TIMESTAMP
import com.isycat.nedo.gpu.vulkan.VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO
import com.isycat.nedo.gpu.vulkan.VkQueryPool
import com.isycat.nedo.gpu.vulkan.VkQueryPoolCreateInfo
import com.isycat.nedo.gpu.vulkan.VkQueryPoolVar
import kotlinx.cinterop.ULongVar
import kotlinx.cinterop.alloc
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.convert
import kotlinx.cinterop.get
import kotlinx.cinterop.invoke
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.value

/** Every run waits for all before it, and the GPU notes its clock when those have ended and when the run has. */
internal class ClockedVulkan(private val gpu: VulkanGpu, shown: Gpu) : ClockedGpu(shown) {
    private val create: PFN_vkCreateQueryPool = gpu.calls.call("CreateQueryPool")
    private val destroy: PFN_vkDestroyQueryPool = gpu.calls.call("DestroyQueryPool")
    private val reset: PFN_vkCmdResetQueryPool = gpu.calls.call("CmdResetQueryPool")
    private val note: PFN_vkCmdWriteTimestamp = gpu.calls.call("CmdWriteTimestamp")
    private val results: PFN_vkGetQueryPoolResults = gpu.calls.call("GetQueryPoolResults")
    private val shares = LinkedHashMap<GpuProgram, Share>()

    override var on: Boolean = false

    override fun program(label: String, code: String, entry: String, slots: List<Slot>): GpuProgram =
        gpu.program(label, code, entry, slots).also { made -> shares.getOrPut(made) { Share(entry) } }

    override suspend fun costs(): List<Share> = shares.values.filter { it.runs > 0 }.sortedByDescending { it.time }

    override fun encoder(): GpuEncoder = VulkanEncoder(gpu.work).let { if (on) Clocked(it) else it }

    private inner class Clocked(private val encoder: VulkanEncoder) : GpuEncoder by encoder {
        private val ran = ArrayList<Share>()
        private val clock: VkQueryPool = memScoped {
            val info = alloc<VkQueryPoolCreateInfo>()
            info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO
            info.queryType = VK_QUERY_TYPE_TIMESTAMP
            info.queryCount = MOST.convert()
            val made = alloc<VkQueryPoolVar>()
            create(gpu.device, info.ptr, null, made.ptr).orFail("make room for times")
            made.value!!
        }

        init {
            reset(encoder.commands, clock, 0u, MOST.convert())
        }

        private fun timed(program: GpuProgram, run: () -> Unit) {
            val index = 2 * ran.size
            check(index + 2 <= MOST) { "more runs than the clock has room for" }
            ran.add(shares.getValue(program))
            gpu.work.barrier(encoder.commands)
            note(encoder.commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, clock, index.convert())
            run()
            note(encoder.commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, clock, (index + 1).convert())
        }

        override fun run(program: GpuProgram, bindings: GpuBindings, groups: Int, rows: Int) {
            if (groups > 0 && rows > 0) timed(program) { encoder.run(program, bindings, groups, rows) }
        }

        override fun run(program: GpuProgram, bindings: GpuBindings, counts: GpuBuffer, offset: Long): Unit =
            timed(program) { encoder.run(program, bindings, counts, offset) }

        override fun submit(): Unit = gpu.work.submit(encoder.commands) {
            if (ran.isNotEmpty()) add()
            destroy(gpu.device, clock, null)
        }

        private fun add(): Unit = memScoped {
            val count = 2 * ran.size
            val times = allocArray<ULongVar>(count)
            results(gpu.device, clock, 0u, count.convert(), (8L * count).convert(), times, 8u, VK_QUERY_RESULT_64_BIT)
                .orFail("read the GPU's clock")
            ran.forEachIndexed { index, share ->
                val took = (times[2 * index + 1] - times[2 * index]).toDouble() * gpu.tick
                share.runs++
                share.time += took
                if (took > IDLE) share.worked++
            }
        }
    }

    private companion object {
        const val MOST = 4096
    }
}
