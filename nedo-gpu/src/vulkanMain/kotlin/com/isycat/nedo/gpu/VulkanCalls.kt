package com.isycat.nedo.gpu

import com.isycat.nedo.gpu.vulkan.*
import kotlinx.cinterop.CFunction
import kotlinx.cinterop.COpaquePointer
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.reinterpret

/** The address of `vkGetInstanceProcAddr` in the machine's Vulkan library, or null where there is none. */
internal expect fun vulkanEntry(): COpaquePointer?

/** Vulkan's functions, looked up by name with [find]. */
internal open class Calls(private val find: (String) -> COpaquePointer?) {
    fun <T : CFunction<*>> call(name: String): CPointer<T> = checkNotNull(find("vk$name")) { "Vulkan has no vk$name here" }.reinterpret()
}

/** The functions of an instance. */
internal class InstanceCalls(find: (String) -> COpaquePointer?) : Calls(find) {
    val destroyInstance: PFN_vkDestroyInstance = call("DestroyInstance")
    val enumeratePhysicalDevices: PFN_vkEnumeratePhysicalDevices = call("EnumeratePhysicalDevices")
    val properties: PFN_vkGetPhysicalDeviceProperties2 = call("GetPhysicalDeviceProperties2")
    val features: PFN_vkGetPhysicalDeviceFeatures2 = call("GetPhysicalDeviceFeatures2")
    val memory: PFN_vkGetPhysicalDeviceMemoryProperties = call("GetPhysicalDeviceMemoryProperties")
    val families: PFN_vkGetPhysicalDeviceQueueFamilyProperties = call("GetPhysicalDeviceQueueFamilyProperties")
    val extensions: PFN_vkEnumerateDeviceExtensionProperties = call("EnumerateDeviceExtensionProperties")
    val createDevice: PFN_vkCreateDevice = call("CreateDevice")
    val deviceCall: PFN_vkGetDeviceProcAddr = call("GetDeviceProcAddr")
    val matrices: PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR? =
        find("vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR")?.reinterpret()
}

/** The functions that make and free what a device holds. */
internal class DeviceCalls(find: (String) -> COpaquePointer?) : Calls(find) {
    val destroyDevice: PFN_vkDestroyDevice = call("DestroyDevice")
    val queue: PFN_vkGetDeviceQueue = call("GetDeviceQueue")
    val createBuffer: PFN_vkCreateBuffer = call("CreateBuffer")
    val destroyBuffer: PFN_vkDestroyBuffer = call("DestroyBuffer")
    val requirements: PFN_vkGetBufferMemoryRequirements = call("GetBufferMemoryRequirements")
    val allocate: PFN_vkAllocateMemory = call("AllocateMemory")
    val free: PFN_vkFreeMemory = call("FreeMemory")
    val bind: PFN_vkBindBufferMemory = call("BindBufferMemory")
    val map: PFN_vkMapMemory = call("MapMemory")
    val createShader: PFN_vkCreateShaderModule = call("CreateShaderModule")
    val destroyShader: PFN_vkDestroyShaderModule = call("DestroyShaderModule")
    val createSetLayout: PFN_vkCreateDescriptorSetLayout = call("CreateDescriptorSetLayout")
    val destroySetLayout: PFN_vkDestroyDescriptorSetLayout = call("DestroyDescriptorSetLayout")
    val createLayout: PFN_vkCreatePipelineLayout = call("CreatePipelineLayout")
    val destroyLayout: PFN_vkDestroyPipelineLayout = call("DestroyPipelineLayout")
    val createPipelines: PFN_vkCreateComputePipelines = call("CreateComputePipelines")
    val destroyPipeline: PFN_vkDestroyPipeline = call("DestroyPipeline")
    val createSets: PFN_vkCreateDescriptorPool = call("CreateDescriptorPool")
    val destroySets: PFN_vkDestroyDescriptorPool = call("DestroyDescriptorPool")
    val allocateSets: PFN_vkAllocateDescriptorSets = call("AllocateDescriptorSets")
    val updateSets: PFN_vkUpdateDescriptorSets = call("UpdateDescriptorSets")
    val commands = CommandCalls(find)
}

/** The functions that record work, hand it over and wait for it. */
internal class CommandCalls(find: (String) -> COpaquePointer?) : Calls(find) {
    val createPool: PFN_vkCreateCommandPool = call("CreateCommandPool")
    val destroyPool: PFN_vkDestroyCommandPool = call("DestroyCommandPool")
    val allocate: PFN_vkAllocateCommandBuffers = call("AllocateCommandBuffers")
    val begin: PFN_vkBeginCommandBuffer = call("BeginCommandBuffer")
    val end: PFN_vkEndCommandBuffer = call("EndCommandBuffer")
    val pipeline: PFN_vkCmdBindPipeline = call("CmdBindPipeline")
    val sets: PFN_vkCmdBindDescriptorSets = call("CmdBindDescriptorSets")
    val dispatch: PFN_vkCmdDispatch = call("CmdDispatch")
    val dispatchIndirect: PFN_vkCmdDispatchIndirect = call("CmdDispatchIndirect")
    val copy: PFN_vkCmdCopyBuffer = call("CmdCopyBuffer")
    val fill: PFN_vkCmdFillBuffer = call("CmdFillBuffer")
    val barrier: PFN_vkCmdPipelineBarrier = call("CmdPipelineBarrier")

    /** These two only where the device was opened with the extension for them. */
    val onlyIf: PFN_vkCmdBeginConditionalRenderingEXT? = find("vkCmdBeginConditionalRenderingEXT")?.reinterpret()
    val always: PFN_vkCmdEndConditionalRenderingEXT? = find("vkCmdEndConditionalRenderingEXT")?.reinterpret()
    val createFence: PFN_vkCreateFence = call("CreateFence")
    val destroyFence: PFN_vkDestroyFence = call("DestroyFence")
    val resetFences: PFN_vkResetFences = call("ResetFences")
    val fenceStatus: PFN_vkGetFenceStatus = call("GetFenceStatus")
    val waitForFences: PFN_vkWaitForFences = call("WaitForFences")
    val submit: PFN_vkQueueSubmit = call("QueueSubmit")
}

/** Stops with [what] failed where Vulkan did not answer with success. */
internal fun VkResult.orFail(what: String) = check(this == VK_SUCCESS) { "Vulkan could not $what: error $this" }
