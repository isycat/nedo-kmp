package com.isycat.nedo.gpu

import com.isycat.nedo.gpu.vulkan.*
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.MemScope
import kotlinx.cinterop.UIntVar
import kotlinx.cinterop.alloc
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.allocArrayOf
import kotlinx.cinterop.convert
import kotlinx.cinterop.cstr
import kotlinx.cinterop.get
import kotlinx.cinterop.invoke
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.reinterpret
import kotlinx.cinterop.toKString
import kotlinx.cinterop.value

internal actual fun directGpu(onProcessor: Boolean): Gpu? {
    val entry: PFN_vkGetInstanceProcAddr = vulkanEntry()?.reinterpret() ?: return null
    return instance(entry)?.let { best(InstanceCalls { name -> memScoped { entry(it, name.cstr.ptr) } }, it, onProcessor) }
}

/** The likeliest to be fast of an instance's devices, opened, or null, and the instance closed, where there is none. */
private fun best(calls: InstanceCalls, instance: VkInstance, onProcessor: Boolean): Gpu? {
    val order = listOf(VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU)
    val best = devices(calls, instance).mapNotNull { Candidate.of(calls, it) }.filter { !onProcessor || it.card.onProcessor }
        .minByOrNull { candidate -> order.indexOf(candidate.type).let { if (it < 0) order.size else it } }
    if (best == null) calls.destroyInstance(instance, null)
    return best?.open { calls.destroyInstance(instance, null) }
}

private const val VERSION = 0x402000u

/** What programs made ahead of time need, for SPIR-V 1.6. */
private const val VERSION_AHEAD = 0x403000u

private fun instance(entry: PFN_vkGetInstanceProcAddr): VkInstance? = memScoped {
    val create: PFN_vkCreateInstance = entry(null, "vkCreateInstance".cstr.ptr)?.reinterpret() ?: return null
    val app = alloc<VkApplicationInfo>()
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO
    app.apiVersion = VERSION_AHEAD
    val info = alloc<VkInstanceCreateInfo>()
    info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
    info.pApplicationInfo = app.ptr
    val made = alloc<VkInstanceVar>()
    if (create(info.ptr, null, made.ptr) == VK_SUCCESS) made.value else null
}

private fun devices(calls: InstanceCalls, instance: VkInstance): List<VkPhysicalDevice> = memScoped {
    val count = alloc<UIntVar>()
    calls.enumeratePhysicalDevices(instance, count.ptr, null)
    val all = allocArray<VkPhysicalDeviceVar>(maxOf(count.value.toInt(), 1))
    calls.enumeratePhysicalDevices(instance, count.ptr, all)
    List(count.value.toInt()) { all[it]!! }
}

/** What a device can do that the library has a use for, as Vulkan lists it. */
private class Wishes(scope: MemScope) {
    val all = scope.alloc<VkPhysicalDeviceFeatures2>()
    val eleven = scope.alloc<VkPhysicalDeviceVulkan11Features>()
    val twelve = scope.alloc<VkPhysicalDeviceVulkan12Features>()
    val matrices = scope.alloc<VkPhysicalDeviceCooperativeMatrixFeaturesKHR>()
    val sums = scope.alloc<VkPhysicalDeviceShaderAtomicFloatFeaturesEXT>()
    val conditions = scope.alloc<VkPhysicalDeviceConditionalRenderingFeaturesEXT>()
    val products = scope.alloc<VkPhysicalDeviceCooperativeMatrix2FeaturesNV>()

    init {
        all.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2
        eleven.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES
        twelve.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES
        matrices.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR
        sums.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT
        conditions.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT
        products.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV
        all.pNext = eleven.ptr
        eleven.pNext = twelve.ptr
    }

    /** Asks for atomic sums of floats too, which only a device that has the extension for them knows of. */
    fun withSums() {
        sums.pNext = twelve.pNext
        twelve.pNext = sums.ptr
    }

    /** Asks for work that is left out as a whole too, which only a device that has the extension for it knows of. */
    fun withConditions() {
        conditions.pNext = twelve.pNext
        twelve.pNext = conditions.ptr
    }

    /** Asks for programs' work on what matrix cores make, which only a device that has the extension for it knows of. */
    fun withProducts() {
        products.pNext = twelve.pNext
        twelve.pNext = products.ptr
    }

    /**
     * See [Gpu.keepsProducts]. The programs take blocks of 16 by 16, added up in 32 bits, which a device has among its
     * [cores] or cuts up by itself.
     */
    fun keepsProducts(cores: Set<Int>) = multiplies &&
        (SUMS_MADE in cores || products.cooperativeMatrixFlexibleDimensions == TRUE) &&
        listOf(
            products.cooperativeMatrixReductions,
            products.cooperativeMatrixConversions,
            products.cooperativeMatrixPerElementOperations,
        ).all { it == TRUE }

    /** Whether programs can use matrix cores on 16-bit floats, where the device has any. */
    val multiplies get() = halves && twelve.vulkanMemoryModel == TRUE

    val addsFloats get() = sums.shaderBufferFloat32Atomics == TRUE && sums.shaderBufferFloat32AtomicAdd == TRUE

    val halves
        get() = listOf(twelve.shaderFloat16, eleven.storageBuffer16BitAccess, eleven.uniformAndStorageBuffer16BitAccess).all { it == TRUE }
}

private val TRUE = VK_TRUE

/** Bits of the sums that the programs made ahead of time ask of matrix cores. */
private const val SUMS_MADE = 32

/** A device the library can compute with, and the family of its queues to use. */
private class Candidate(
    private val calls: InstanceCalls,
    private val device: VkPhysicalDevice,
    private val family: UInt,
    val type: VkPhysicalDeviceType,
    val card: Card,
    private val tick: Float,
    /** Whether it can leave recorded work out as a whole. */
    private val leavesOut: Boolean,
) {
    fun open(closeInstance: () -> Unit): Gpu = memScoped {
        val queue = alloc<VkDeviceQueueCreateInfo>()
        queue.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO
        queue.queueFamilyIndex = family
        queue.queueCount = 1u
        queue.pQueuePriorities = allocArrayOf(1f)
        val wishes = Wishes(this)
        // As WebGPU has it, a program that reads past a buffer's end reads something of that buffer, and no more.
        wishes.all.features.robustBufferAccess = TRUE
        if (card.halves) {
            wishes.twelve.shaderFloat16 = TRUE
            wishes.eleven.storageBuffer16BitAccess = TRUE
            wishes.eleven.uniformAndStorageBuffer16BitAccess = TRUE
        }
        val info = alloc<VkDeviceCreateInfo>()
        if (card.matrixCores.isNotEmpty() || card.keepsProducts) {
            wishes.twelve.vulkanMemoryModel = TRUE
            wishes.matrices.cooperativeMatrix = TRUE
            wishes.twelve.pNext = wishes.matrices.ptr
        }
        if (card.keepsProducts) {
            wishes.products.cooperativeMatrixReductions = TRUE
            wishes.products.cooperativeMatrixConversions = TRUE
            wishes.products.cooperativeMatrixPerElementOperations = TRUE
            wishes.products.cooperativeMatrixFlexibleDimensions = if (card.matrixCores.isEmpty()) TRUE else VK_FALSE
            wishes.withProducts()
        }
        if (card.addsFloats) {
            wishes.sums.shaderBufferFloat32Atomics = TRUE
            wishes.sums.shaderBufferFloat32AtomicAdd = TRUE
            wishes.withSums()
        }
        if (leavesOut) {
            wishes.conditions.conditionalRendering = TRUE
            wishes.withConditions()
        }
        val used = listOfNotNull(
            MATRICES.takeIf { card.matrixCores.isNotEmpty() || card.keepsProducts },
            PRODUCTS.takeIf { card.keepsProducts },
            SUMS.takeIf { card.addsFloats },
            CONDITIONS.takeIf { leavesOut },
        )
        info.enabledExtensionCount = used.size.convert()
        info.ppEnabledExtensionNames = allocArrayOf(used.map { it.cstr.ptr })
        info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO
        info.pNext = wishes.all.ptr
        info.queueCreateInfoCount = 1u
        info.pQueueCreateInfos = queue.ptr
        val made = alloc<VkDeviceVar>()
        calls.createDevice(device, info.ptr, null, made.ptr).orFail("open ${card.name}")
        val opened = made.value!!
        val deviceCalls = DeviceCalls { name -> memScoped { calls.deviceCall(opened, name.cstr.ptr) } }
        VulkanGpu(opened, deviceCalls, VulkanWork(opened, deviceCalls, family, memoryKinds()), card, tick, closeInstance)
    }

    private fun MemScope.memoryKinds(): List<UInt> {
        val memory = alloc<VkPhysicalDeviceMemoryProperties>()
        calls.memory(device, memory.ptr)
        return List(memory.memoryTypeCount.toInt()) { memory.memoryTypes[it].propertyFlags }
    }

    companion object {
        private const val MATRICES = "VK_KHR_cooperative_matrix"
        private const val PRODUCTS = "VK_NV_cooperative_matrix2"
        private const val SIZES = "VK_EXT_subgroup_size_control"
        private val TEAMWORK = VK_SUBGROUP_FEATURE_BASIC_BIT or VK_SUBGROUP_FEATURE_BALLOT_BIT or
            VK_SUBGROUP_FEATURE_ARITHMETIC_BIT or VK_SUBGROUP_FEATURE_SHUFFLE_BIT
        private const val SUMS = "VK_EXT_shader_atomic_float"

        /** Some GPUs allow more buffers at once than an `Int` holds, and no program uses as many as this. */
        private const val MANY_BUFFERS = 64u
        private const val CONDITIONS = "VK_EXT_conditional_rendering"

        /** [device] if the library can use it: Vulkan 1.2, and workgroups as large as WebGPU's. */
        fun of(calls: InstanceCalls, device: VkPhysicalDevice): Candidate? = memScoped {
            val three = alloc<VkPhysicalDeviceMaintenance3Properties>()
            three.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES
            val properties = alloc<VkPhysicalDeviceProperties2>()
            properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2
            properties.pNext = three.ptr
            val teams = alloc<VkPhysicalDeviceSubgroupProperties>()
            teams.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES
            three.pNext = teams.ptr
            val sizes = alloc<VkPhysicalDeviceSubgroupSizeControlProperties>()
            sizes.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES
            if (SIZES in extensions(calls, device)) teams.pNext = sizes.ptr
            calls.properties(device, properties.ptr)
            val limits = properties.properties.limits
            val family = family(calls, device)
            val lanes = minOf(limits.maxComputeWorkGroupInvocations, limits.maxComputeWorkGroupSize[0])
            if (properties.properties.apiVersion < VERSION || lanes < LANES || family == null) return null
            val wishes = wishes(calls, device)
            val type = properties.properties.deviceType
            val cores = if (wishes.multiplies) matrixCores(calls, device) else emptySet()
            val ahead = properties.properties.apiVersion >= VERSION_AHEAD && teams.canWork()
            val card = Card(
                "Vulkan, directly (${properties.properties.deviceName.toKString()})",
                type == VK_PHYSICAL_DEVICE_TYPE_CPU,
                wishes.halves,
                cores,
                wishes.addsFloats,
                if (teams.canWork()) teamOf(sizes.minSubgroupSize.toInt(), sizes.maxSubgroupSize.toInt()) else 0,
                ahead && wishes.keepsProducts(cores),
                Room(
                    minOf(limits.maxStorageBufferRange.toULong(), three.maxMemoryAllocationSize, Long.MAX_VALUE.toULong()).toLong(),
                    limits.maxComputeSharedMemorySize.toInt(),
                    minOf(limits.maxPerStageDescriptorStorageBuffers, limits.maxDescriptorSetStorageBuffers, MANY_BUFFERS).toInt(),
                ),
            )
            Candidate(calls, device, family, type, card, limits.timestampPeriod, wishes.conditions.conditionalRendering == TRUE)
        }

        /** What [device] can do of all the library has a use for. */
        private fun MemScope.wishes(calls: InstanceCalls, device: VkPhysicalDevice): Wishes {
            val wishes = Wishes(this)
            val extensions = extensions(calls, device)
            if (SUMS in extensions) wishes.withSums()
            if (CONDITIONS in extensions) wishes.withConditions()
            if (PRODUCTS in extensions) wishes.withProducts()
            calls.features(device, wishes.all.ptr)
            return wishes
        }

        private fun MemScope.family(calls: InstanceCalls, device: VkPhysicalDevice): UInt? {
            val count = alloc<UIntVar>()
            calls.families(device, count.ptr, null)
            val all = allocArray<VkQueueFamilyProperties>(count.value.toInt())
            calls.families(device, count.ptr, all)
            return (0 until count.value.toInt()).firstOrNull { all[it].queueFlags and VK_QUEUE_COMPUTE_BIT != 0u }?.toUInt()
        }

        /** Whether the invocations of a subgroup can tell each other what [Gpu.team] promises. */
        private fun VkPhysicalDeviceSubgroupProperties.canWork(): Boolean =
            supportedStages and VK_SHADER_STAGE_COMPUTE_BIT != 0u && supportedOperations and TEAMWORK == TEAMWORK

        /** See [Gpu.matrixCores]. */
        private fun MemScope.matrixCores(calls: InstanceCalls, device: VkPhysicalDevice): Set<Int> {
            val ask = calls.matrices?.takeIf { MATRICES in extensions(calls, device) } ?: return emptySet()
            val count = alloc<UIntVar>()
            ask(device, count.ptr, null)
            val all = allocArray<VkCooperativeMatrixPropertiesKHR>(maxOf(count.value.toInt(), 1))
            for (i in 0 until count.value.toInt()) all[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR
            ask(device, count.ptr, all)
            return (0 until count.value.toInt()).map { all[it] }.filter { it.isSquare() && it.isOfHalves() }.mapNotNull {
                when (it.ResultType) {
                    VK_COMPONENT_TYPE_FLOAT16_KHR -> 16
                    VK_COMPONENT_TYPE_FLOAT32_KHR -> 32
                    else -> null
                }
            }.toSet()
        }

        private fun VkCooperativeMatrixPropertiesKHR.isSquare() =
            listOf(MSize, NSize, KSize).all { it.toInt() == MatrixCores.SIDE } && scope == VK_SCOPE_SUBGROUP_KHR

        private fun VkCooperativeMatrixPropertiesKHR.isOfHalves() =
            AType == VK_COMPONENT_TYPE_FLOAT16_KHR && BType == VK_COMPONENT_TYPE_FLOAT16_KHR && CType == ResultType

        private fun MemScope.extensions(calls: InstanceCalls, device: VkPhysicalDevice): List<String> {
            val count = alloc<UIntVar>()
            calls.extensions(device, null, count.ptr, null)
            val all: CPointer<VkExtensionProperties> = allocArray(maxOf(count.value.toInt(), 1))
            calls.extensions(device, null, count.ptr, all)
            return List(count.value.toInt()) { all[it].extensionName.toKString() }
        }

        /** Invocations in the largest workgroups of the library's programs. */
        private const val LANES = 256u
    }
}
