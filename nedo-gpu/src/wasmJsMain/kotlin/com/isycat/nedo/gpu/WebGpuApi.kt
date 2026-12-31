package com.isycat.nedo.gpu

/** The parts of the browser's `GPUDevice` that take no descriptor. */
internal external interface JsDevice : JsAny {
    val queue: JsAny

    fun createCommandEncoder(): JsEncoder

    fun destroy()
}

internal external interface JsEncoder : JsAny {
    fun finish(): JsAny
}

internal external interface JsMemory : JsAny {
    fun destroy()

    fun unmap()
}

/** Calls [done] with what [promise] settles to, or [failed] with why it did not. */
internal fun settle(promise: JsAny, done: (JsAny?) -> Unit, failed: (String) -> Unit): Unit =
    js("{ promise.then(value => done(value ?? null), error => failed(String(error))); }")

/** A promise of an adapter, or null in a browser without WebGPU. */
internal fun requestAdapter(onProcessor: Boolean): JsAny? = js(
    """globalThis.navigator?.gpu?.requestAdapter(
            onProcessor ? { forceFallbackAdapter: true } : { powerPreference: 'high-performance' }) ?? null""",
)

/** Asks for the largest buffers the adapter has: fine cloth's buffers can pass the defaults. */
internal fun requestDevice(adapter: JsAny): JsAny = js(
    """adapter.requestDevice({ requiredLimits: {
            maxBufferSize: adapter.limits.maxBufferSize,
            maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
            maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage,
            maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize,
        }, requiredFeatures: ['shader-f16', 'subgroups'].filter(name => adapter.features.has(name)) })""",
)

/** How many invocations a subgroup has at the least or at the [most], or 0 where programs can not use them as the library does. */
internal fun subgroupSize(adapter: JsAny, most: Boolean): Int = js(
    """adapter.features.has('subgroups') && navigator.gpu.wgslLanguageFeatures.has('subgroup_id')
            ? (most ? adapter.info.subgroupMaxSize : adapter.info.subgroupMinSize) ?? 0 : 0""",
)

internal fun hasHalves(device: JsAny): Boolean = js("device.features.has('shader-f16')")

/** Whether the browser's WGSL has `dot4I8Packed`. */
internal fun multipliesBytes(): Boolean = js("navigator.gpu.wgslLanguageFeatures?.has('packed_4x8_integer_dot_product') ?? false")

internal fun workgroupMemory(device: JsAny): Int = js("device.limits.maxComputeWorkgroupStorageSize")

internal fun buffersAtOnce(device: JsAny): Int = js("device.limits.maxStorageBuffersPerShaderStage")

/** The most bytes one buffer of [device] can hold and a program still work on all of it. */
internal fun largestBuffer(device: JsAny): Double = js("Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize)")

internal fun adapterName(adapter: JsAny): String =
    js("(i => i?.description || [i?.vendor, i?.architecture].filter(Boolean).join(' ') || 'unknown')(adapter.info)")

internal fun computesOnProcessor(adapter: JsAny): Boolean =
    js("Boolean(adapter.info?.isFallbackAdapter ?? adapter.isFallbackAdapter) || adapter.info?.architecture === 'swiftshader'")

internal fun onUncapturedError(device: JsAny, tell: (String) -> Unit): Unit =
    js("{ device.addEventListener('uncapturederror', event => tell(String(event.error?.message ?? event.error))); }")

/** [use] is `STORAGE`, `UNIFORM` or `MAP_READ`. */
internal fun createBuffer(device: JsAny, label: String, size: Double, use: String): JsMemory = js(
    """device.createBuffer({ label, size, usage: use === 'MAP_READ'
            ? GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
            : GPUBufferUsage[use] | (use === 'STORAGE' ? GPUBufferUsage.INDIRECT : 0) | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC })""",
)

/** Sends [size] bytes of this module's own [memory], which start at [address]. */
internal fun writeBufferFromHere(queue: JsAny, buffer: JsAny, offset: Double, memory: JsAny, address: Int, size: Int): Unit =
    js("queue.writeBuffer(buffer, offset, memory.buffer, address >>> 0, size)")

/** A promise that settles once [size] bytes of [buffer] can be read. */
internal fun mapForReading(buffer: JsAny, size: Double): JsAny = js("buffer.mapAsync(GPUMapMode.READ, 0, size)")

/** Copies [size] mapped bytes of [buffer] into this module's own [memory] at [address]. */
internal fun copyMappedToHere(buffer: JsAny, memory: JsAny, address: Int, size: Int): Unit =
    js("{ new Uint8Array(memory.buffer, address >>> 0, size).set(new Uint8Array(buffer.getMappedRange(0, size))); }")

internal fun jsList(): JsAny = js("[]")

internal fun add(list: JsAny, item: JsAny): Unit = js("{ list.push(item); }")

/** [type] is `read-only-storage`, `storage` or `uniform`. Visible to the compute stage. */
internal fun layoutEntry(binding: Int, type: String): JsAny = js("({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })")

internal fun createBindGroupLayout(device: JsAny, label: String, entries: JsAny): JsAny =
    js("device.createBindGroupLayout({ label, entries })")

internal fun createComputePipeline(device: JsAny, label: String, layout: JsAny, code: String, entryPoint: String): JsAny = js(
    """device.createComputePipeline({
            label,
            layout: device.createPipelineLayout({ label, bindGroupLayouts: [layout] }),
            compute: { module: device.createShaderModule({ label, code }), entryPoint },
        })""",
)

internal fun boundBuffer(binding: Int, buffer: JsAny): JsAny = js("({ binding, resource: { buffer } })")

internal fun createBindGroup(device: JsAny, layout: JsAny, entries: JsAny): JsAny = js("device.createBindGroup({ layout, entries })")

internal fun beginPass(encoder: JsAny): JsAny = js("encoder.beginComputePass()")

internal fun setUp(pass: JsAny, pipeline: JsAny, group: JsAny): Unit = js("{ pass.setPipeline(pipeline); pass.setBindGroup(0, group); }")

internal fun dispatch(pass: JsAny, groups: Int, rows: Int): Unit = js("pass.dispatchWorkgroups(groups, rows)")

internal fun dispatchIndirect(pass: JsAny, counts: JsAny, offset: Double): Unit = js("pass.dispatchWorkgroupsIndirect(counts, offset)")

internal fun endPass(pass: JsAny): Unit = js("pass.end()")

internal fun copyBuffer(encoder: JsAny, from: JsAny, fromOffset: Double, to: JsAny, toOffset: Double, size: Double): Unit =
    js("encoder.copyBufferToBuffer(from, fromOffset, to, toOffset, size)")

internal fun submit(queue: JsAny, commands: JsAny): Unit = js("queue.submit([commands])")
