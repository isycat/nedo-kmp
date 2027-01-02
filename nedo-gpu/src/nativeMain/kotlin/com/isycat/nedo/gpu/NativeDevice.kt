package com.isycat.nedo.gpu

import com.isycat.nedo.gpu.wgpu.*
import kotlinx.cinterop.StableRef
import kotlinx.cinterop.alloc
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.asStableRef
import kotlinx.cinterop.convert
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.readBytes
import kotlinx.cinterop.readValue
import kotlinx.cinterop.set
import kotlinx.cinterop.staticCFunction
import kotlinx.cinterop.useContents
import kotlinx.cinterop.value

/**
 * Calls [done] before it returns. An NVIDIA card from the RTX 30 series on is used through CUDA, which is the fastest there and needs nothing but its driver,
 * unless the driver is too old for it. Any other GPU is used through Vulkan directly: only so can programs use its matrix cores to the full, and
 * rely on how many invocations run in step. Null if there is no Vulkan or Metal to compute with either.
 */
public actual fun openGpu(onProcessor: Boolean, onError: (String) -> Unit, done: (Gpu?) -> Unit): Unit =
    done((if (onProcessor) null else nvidiaGpu() ?: otherGpu()) ?: wgpuGpu(onProcessor, onError))

/** The GPU through Vulkan directly, unless that is only the processor's stand-in for one. */
private fun otherGpu(): Gpu? = directGpu(onProcessor = false)?.let { gpu ->
    gpu.takeIf { !it.onProcessor }.also { if (it == null) gpu.close() }
}

/** Some GPUs allow more buffers at once than an `Int` holds, and no program uses as many as this. */
private const val MANY_BUFFERS = 64u

/** The GPU, or with [onProcessor] the processor's stand-in for one, through Vulkan or Metal as wgpu uses them. */
internal fun wgpuGpu(onProcessor: Boolean, onError: (String) -> Unit): Gpu? = memScoped {
    val options = alloc<WGPUInstanceExtras>()
    options.chain.sType = WGPUSType_InstanceExtras.convert()
    options.backends = WGPUInstanceBackend_Vulkan or WGPUInstanceBackend_Metal
    val descriptor = alloc<WGPUInstanceDescriptor>()
    descriptor.nextInChain = options.chain.ptr
    val instance = checkNotNull(nedo_wgpuCreateInstance(descriptor.ptr))
    val adapter = (if (onProcessor) null else adapter(instance, onProcessor = false)) ?: adapter(instance, onProcessor = true)
    if (adapter == null) {
        nedo_wgpuInstanceRelease(instance)
        return null
    }
    val info = alloc<WGPUAdapterInfo>()
    nedo_wgpuAdapterGetInfo(adapter, info.ptr)
    val api = if (info.backendType == WGPUBackendType_Metal) "Metal" else "Vulkan"
    val name = "$api (${info.device.text()})"
    val processor = info.adapterType == WGPUAdapterType_CPU
    nedo_wgpuAdapterInfoFreeMembers(info.readValue())
    val limits = alloc<WGPULimits>()
    nedo_wgpuAdapterGetLimits(adapter, limits.ptr)
    val largest = minOf(limits.maxBufferSize, limits.maxStorageBufferBindingSize).toLong()
    val halves = nedo_wgpuAdapterHasFeature(adapter, WGPUFeatureName_ShaderF16) != 0u
    val sums = nedo_wgpuAdapterMatrixCores(adapter).toInt()
    val cores = listOf(16, 32).filterIndexed { bit, _ -> halves && sums shr bit and 1 == 1 }.toSet()
    val shared = limits.maxComputeWorkgroupStorageSize.toInt()
    val adds = nedo_wgpuAdapterHasFeature(adapter, WGPUNativeFeature_ShaderFloat32Atomic) != 0u
    val team = nedo_wgpuAdapterTeam(adapter).toInt()
    val atOnce = limits.maxStorageBuffersPerShaderStage.coerceAtMost(MANY_BUFFERS).toInt()
    val card = Card(name, processor, halves, cores, adds, teamOf(team, team), Room(largest, shared, atOnce))
    NativeGpu(instance, adapter, device(adapter, cores.isNotEmpty(), onError), card)
}

private fun adapter(instance: WGPUInstance, onProcessor: Boolean): WGPUAdapter? = memScoped {
    val options = alloc<WGPURequestAdapterOptions>()
    options.featureLevel = WGPUFeatureLevel_Core
    options.powerPreference = if (onProcessor) WGPUPowerPreference_LowPower else WGPUPowerPreference_HighPerformance
    options.forceFallbackAdapter = if (onProcessor) 1u else 0u
    val answer = Answer<WGPUAdapter>()
    val reference = StableRef.create(answer)
    val callback = alloc<WGPURequestAdapterCallbackInfo>()
    callback.mode = WGPUCallbackMode_AllowSpontaneous
    callback.userdata1 = reference.asCPointer()
    callback.callback = staticCFunction { status, adapter, _, userData, _ ->
        if (status == WGPURequestAdapterStatus_Success) userData!!.asStableRef<Answer<WGPUAdapter>>().get().value = adapter
    }
    nedo_wgpuInstanceRequestAdapter(instance, options.ptr, callback.readValue())
    reference.dispose()
    answer.value
}

/**
 * What the library uses where a GPU has it: 16-bit floats, atomic sums, subgroups, and the GPU's own clock, which only
 * timings read.
 */
private val wished =
    listOf(WGPUFeatureName_ShaderF16, WGPUNativeFeature_ShaderFloat32Atomic, WGPUNativeFeature_Subgroup, WGPUFeatureName_TimestampQuery)

private fun device(adapter: WGPUAdapter, cores: Boolean, onError: (String) -> Unit): WGPUDevice = memScoped {
    val limits = alloc<WGPULimits>()
    nedo_wgpuAdapterGetLimits(adapter, limits.ptr)
    val descriptor = alloc<WGPUDeviceDescriptor>()
    descriptor.requiredLimits = limits.ptr
    val had = wished.filter { nedo_wgpuAdapterHasFeature(adapter, it) != 0u } +
        if (cores) listOf(WGPUNativeFeature_CooperativeMatrix) else emptyList()
    val features = allocArray<WGPUFeatureNameVar>(wished.size + 1)
    had.forEachIndexed { index, feature -> features[index] = feature }
    descriptor.requiredFeatureCount = had.size.convert()
    descriptor.requiredFeatures = features
    descriptor.uncapturedErrorCallbackInfo.userdata1 = StableRef.create(onError).asCPointer()
    descriptor.uncapturedErrorCallbackInfo.callback = staticCFunction { _, _, message, userData, _ ->
        message.useContents { text() }.let { userData!!.asStableRef<(String) -> Unit>().get()(it) }
    }
    val answer = Answer<WGPUDevice>()
    val reference = StableRef.create(answer)
    val callback = alloc<WGPURequestDeviceCallbackInfo>()
    callback.mode = WGPUCallbackMode_AllowSpontaneous
    callback.userdata1 = reference.asCPointer()
    callback.callback = staticCFunction { status, device, message, userData, _ ->
        val told = userData!!.asStableRef<Answer<WGPUDevice>>().get()
        if (status == WGPURequestDeviceStatus_Success) told.value = device else told.error = message.useContents { text() }
    }
    nedo_wgpuAdapterRequestDevice(adapter, descriptor.ptr, callback.readValue())
    reference.dispose()
    checkNotNull(answer.value) { "The GPU cannot be used: ${answer.error}" }
}

/** What a callback of wgpu gives back. wgpu calls it before the request returns. */
private class Answer<T : Any> {
    var value: T? = null
    var error: String = ""
}

private fun WGPUStringView.text(): String = data?.readBytes(length.toInt())?.decodeToString().orEmpty()
