package com.isycat.nedo.gpu

import com.isycat.nedo.gpu.wgpu.*
import kotlinx.cinterop.MemScope
import kotlinx.cinterop.StableRef
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.alloc
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.asStableRef
import kotlinx.cinterop.convert
import kotlinx.cinterop.cstr
import kotlinx.cinterop.get
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.readBytes
import kotlinx.cinterop.readValue
import kotlinx.cinterop.reinterpret
import kotlinx.cinterop.staticCFunction
import kotlinx.cinterop.useContents
import kotlinx.cinterop.usePinned
import kotlinx.cinterop.value
import platform.posix.memcpy

/** What the device is and what it can do. */
internal class Card(
    val name: String,
    val onProcessor: Boolean,
    val halves: Boolean,
    val matrixCores: Set<Int>,
    val addsFloats: Boolean,
    val team: Int,
    val keepsProducts: Boolean,
    val room: Room,
)

/** How much a program may hold: bytes in a buffer, bytes a workgroup shares, and buffers at once. */
internal class Room(val largestBuffer: Long, val workgroupMemory: Int, val buffersAtOnce: Int)

/** WebGPU through the library's own copy of wgpu-native, on Vulkan or Metal. */
internal class NativeGpu(
    private val instance: WGPUInstance,
    private val adapter: WGPUAdapter,
    internal val device: WGPUDevice,
    card: Card,
) : Gpu {
    override val name: String = card.name
    override val onProcessor: Boolean = card.onProcessor
    override val largestBuffer: Long = card.room.largestBuffer
    override val halves: Boolean = card.halves
    override val matrixCores: Set<Int> = card.matrixCores
    override val workgroupMemory: Int = card.room.workgroupMemory
    override val addsFloats: Boolean = card.addsFloats
    override val team: Int = card.team
    override val keepsProducts: Boolean = card.keepsProducts
    override val buffersAtOnce: Int = card.room.buffersAtOnce
    internal val queue: WGPUQueue = checkNotNull(nedo_wgpuDeviceGetQueue(device))

    override fun buffer(label: String, bytes: Long, uniform: Boolean): GpuBuffer {
        val use = if (uniform) WGPUBufferUsage_Uniform else WGPUBufferUsage_Storage or WGPUBufferUsage_Indirect
        return buffer(label, bytes, use or WGPUBufferUsage_CopyDst or WGPUBufferUsage_CopySrc)
    }

    private fun buffer(label: String, bytes: Long, usage: WGPUBufferUsage): NativeBuffer = memScoped {
        require(bytes > 0 && bytes % 4 == 0L) { "a buffer holds a multiple of 4 bytes, not $bytes" }
        val descriptor = alloc<WGPUBufferDescriptor>()
        text(descriptor.label, label)
        descriptor.usage = usage
        descriptor.size = bytes.convert()
        NativeBuffer(checkNotNull(nedo_wgpuDeviceCreateBuffer(device, descriptor.ptr)), bytes)
    }

    override fun write(buffer: GpuBuffer, data: FloatArray, count: Int, offset: Long) {
        if (count == 0) return
        require(offset + 4L * count <= buffer.bytes) { "writes past the end of a buffer of ${buffer.bytes} bytes" }
        data.usePinned { nedo_wgpuQueueWriteBuffer(queue, buffer.wgpu, offset.convert(), it.addressOf(0), (4L * count).convert()) }
    }

    override fun write(buffer: GpuBuffer, data: IntArray, count: Int, offset: Long) {
        if (count == 0) return
        require(offset + 4L * count <= buffer.bytes) { "writes past the end of a buffer of ${buffer.bytes} bytes" }
        data.usePinned { nedo_wgpuQueueWriteBuffer(queue, buffer.wgpu, offset.convert(), it.addressOf(0), (4L * count).convert()) }
    }

    private val programs = ProgramCache<NativeProgram>()

    override fun program(label: String, code: String, entry: String, slots: List<Slot>): GpuProgram =
        programs.get(code, entry, slots) { compile(label, code, entry, slots) }

    private fun compile(label: String, code: String, entry: String, slots: List<Slot>): NativeProgram = memScoped {
        val entries = allocArray<WGPUBindGroupLayoutEntry>(slots.size)
        slots.forEachIndexed { index, slot ->
            entries[index].binding = index.convert()
            entries[index].visibility = WGPUShaderStage_Compute
            entries[index].buffer.type = when (slot) {
                Slot.READ -> WGPUBufferBindingType_ReadOnlyStorage
                Slot.WRITE -> WGPUBufferBindingType_Storage
                Slot.UNIFORM -> WGPUBufferBindingType_Uniform
            }
        }
        val group = alloc<WGPUBindGroupLayoutDescriptor>()
        text(group.label, label)
        group.entryCount = slots.size.convert()
        group.entries = entries
        val groupLayout = checkNotNull(nedo_wgpuDeviceCreateBindGroupLayout(device, group.ptr))
        val layout = alloc<WGPUPipelineLayoutDescriptor>()
        text(layout.label, label)
        layout.bindGroupLayoutCount = 1u
        layout.bindGroupLayouts = alloc<WGPUBindGroupLayoutVar>().also { it.value = groupLayout }.ptr
        val pipelineLayout = checkNotNull(nedo_wgpuDeviceCreatePipelineLayout(device, layout.ptr))
        nedo_wgpuDevicePushErrorScope(device, WGPUErrorFilter_Validation)
        val ahead = Ahead.of(code)
        val shader = if (ahead == null) shader(label, code) else shader(label, ahead)
        val descriptor = alloc<WGPUComputePipelineDescriptor>()
        text(descriptor.label, label)
        descriptor.layout = pipelineLayout
        descriptor.compute.module = shader
        text(descriptor.compute.entryPoint, if (ahead == null) entry else "main")
        val pipeline = checkNotNull(nedo_wgpuDeviceCreateComputePipeline(device, descriptor.ptr))
        rejection()?.let { error("The GPU rejected the program $label: $it") }
        nedo_wgpuShaderModuleRelease(shader)
        nedo_wgpuPipelineLayoutRelease(pipelineLayout)
        NativeProgram(pipeline, groupLayout, slots.size)
    }

    private fun MemScope.shader(label: String, code: String): WGPUShaderModule {
        val source = alloc<WGPUShaderSourceWGSL>()
        source.chain.sType = WGPUSType_ShaderSourceWGSL
        text(source.code, code)
        val module = alloc<WGPUShaderModuleDescriptor>()
        text(module.label, label)
        module.nextInChain = source.chain.ptr
        // Every loop of the library's programs ends, so none is given a counter that would end it.
        val checks = WGPUShaderRuntimeChecks_BoundsChecks
        return checkNotNull(nedo_wgpuDeviceCreateShaderModuleTrusted(device, module.ptr, checks))
    }

    private fun MemScope.shader(label: String, ahead: Ahead): WGPUShaderModule = ahead.words().usePinned { words ->
        val module = alloc<WGPUShaderModuleDescriptorSpirV>()
        text(module.label, label)
        module.sourceSize = words.get().size.convert()
        module.source = words.addressOf(0).reinterpret()
        checkNotNull(nedo_wgpuDeviceCreateShaderModuleSpirV(device, module.ptr))
    }

    /** Ends the watch for what the GPU rejects that [compile] began, and gives what it said, if it rejected anything. */
    private fun MemScope.rejection(): String? {
        val said = Said()
        val reference = StableRef.create(said)
        val callback = alloc<WGPUPopErrorScopeCallbackInfo>()
        callback.mode = WGPUCallbackMode_AllowProcessEvents
        callback.userdata1 = reference.asCPointer()
        callback.callback = staticCFunction { _, kind, message, userData, _ ->
            if (kind != WGPUErrorType_NoError) {
                userData!!.asStableRef<Said>().get().text = message.useContents { data?.readBytes(length.toInt())?.decodeToString() }
            }
        }
        // wgpu-native answers before this returns.
        nedo_wgpuDevicePopErrorScope(device, callback.readValue())
        reference.dispose()
        return said.text
    }

    private class Said(var text: String? = null)

    override fun bindings(program: GpuProgram, buffers: List<GpuBuffer>): GpuBindings = memScoped {
        program as NativeProgram
        require(buffers.size == program.slots) { "the program has ${program.slots} slots and was given ${buffers.size} buffers" }
        val entries = allocArray<WGPUBindGroupEntry>(buffers.size)
        buffers.forEachIndexed { index, buffer ->
            entries[index].binding = index.convert()
            entries[index].buffer = buffer.wgpu
            entries[index].size = buffer.bytes.convert()
        }
        val descriptor = alloc<WGPUBindGroupDescriptor>()
        descriptor.layout = program.layout
        descriptor.entryCount = buffers.size.convert()
        descriptor.entries = entries
        NativeBindings(checkNotNull(nedo_wgpuDeviceCreateBindGroup(device, descriptor.ptr)))
    }

    override fun encoder(): GpuEncoder = NativeEncoder(checkNotNull(nedo_wgpuDeviceCreateCommandEncoder(device, null)), queue)

    override fun read(buffer: GpuBuffer, count: Int, offset: Long, done: (FloatArray) -> Unit) {
        readBytes(buffer, 4L * count, offset) { from ->
            val numbers = FloatArray(count)
            numbers.usePinned { memcpy(it.addressOf(0), from, (4L * count).convert()) }
            done(numbers)
        }
    }

    override fun readInts(buffer: GpuBuffer, count: Int, offset: Long, done: (IntArray) -> Unit) {
        readBytes(buffer, 4L * count, offset) { from ->
            val numbers = IntArray(count)
            numbers.usePinned { memcpy(it.addressOf(0), from, (4L * count).convert()) }
            done(numbers)
        }
    }

    /** Copies part of [buffer] to memory the processor can see, and gives [take] a pointer to it once it is there. */
    private fun readBytes(buffer: GpuBuffer, bytes: Long, offset: Long, take: (kotlinx.cinterop.COpaquePointer) -> Unit) {
        require(bytes > 0 && offset + bytes <= buffer.bytes) { "reads past the end of a buffer of ${buffer.bytes} bytes" }
        val copy = buffer("read back", bytes, WGPUBufferUsage_CopyDst or WGPUBufferUsage_MapRead)
        val encoder = encoder()
        encoder.copy(buffer, copy, bytes, offset)
        encoder.submit()
        val read = Read(copy, bytes, take)
        memScoped {
            val callback = alloc<WGPUBufferMapCallbackInfo>()
            callback.mode = WGPUCallbackMode_AllowProcessEvents
            callback.userdata1 = StableRef.create(read).asCPointer()
            callback.callback = staticCFunction { status, _, userData, _ ->
                val reference = userData!!.asStableRef<Read>()
                reference.get().finish(status == WGPUMapAsyncStatus_Success)
                reference.dispose()
            }
            nedo_wgpuBufferMapAsync(copy.wgpu, WGPUMapMode_Read, 0u, bytes.convert(), callback.readValue())
        }
    }

    override fun poll(wait: Boolean) {
        nedo_wgpuDevicePoll(device, if (wait) 1u else 0u, null)
    }

    override fun close() {
        poll(wait = true)
        programs.all().forEach { it.close() }
        nedo_wgpuQueueRelease(queue)
        nedo_wgpuDeviceRelease(device)
        nedo_wgpuAdapterRelease(adapter)
        nedo_wgpuInstanceRelease(instance)
    }
}

/** One read on its way back from the GPU. */
private class Read(private val copy: NativeBuffer, private val bytes: Long, private val take: (kotlinx.cinterop.COpaquePointer) -> Unit) {
    fun finish(mapped: Boolean) {
        check(mapped) { "the GPU could not hand back $bytes bytes" }
        take(checkNotNull(nedo_wgpuBufferGetConstMappedRange(copy.wgpu, 0u, bytes.convert())))
        nedo_wgpuBufferUnmap(copy.wgpu)
        copy.close()
    }
}

internal class NativeBuffer(val wgpu: WGPUBuffer, override val bytes: Long) : GpuBuffer {
    /** Frees the memory now. wgpu first finishes what still uses it. */
    override fun close() {
        nedo_wgpuBufferDestroy(wgpu)
        nedo_wgpuBufferRelease(wgpu)
    }
}

internal val GpuBuffer.wgpu: WGPUBuffer get() = (this as NativeBuffer).wgpu

internal class NativeProgram(val pipeline: WGPUComputePipeline, val layout: WGPUBindGroupLayout, val slots: Int) : GpuProgram {
    fun close() {
        nedo_wgpuComputePipelineRelease(pipeline)
        nedo_wgpuBindGroupLayoutRelease(layout)
    }
}

internal class NativeBindings(val wgpu: WGPUBindGroup) : GpuBindings {
    override fun close(): Unit = nedo_wgpuBindGroupRelease(wgpu)
}

/**
 * Records work for wgpu. Runs that follow each other share one compute pass, which costs far less than a pass each:
 * a time step is hundreds of runs.
 */
internal class NativeEncoder(private val encoder: WGPUCommandEncoder, private val queue: WGPUQueue) : GpuEncoder {
    private var pass: WGPUComputePassEncoder? = null

    override fun run(program: GpuProgram, bindings: GpuBindings, groups: Int, rows: Int) {
        if (groups == 0) return
        nedo_wgpuComputePassEncoderDispatchWorkgroups(ready(program, bindings), groups.convert(), rows.convert(), 1u)
    }

    override fun run(program: GpuProgram, bindings: GpuBindings, counts: GpuBuffer, offset: Long) {
        nedo_wgpuComputePassEncoderDispatchWorkgroupsIndirect(ready(program, bindings), counts.wgpu, offset.convert())
    }

    /** The open pass, set up to run [program] on [bindings]. */
    private fun ready(program: GpuProgram, bindings: GpuBindings): WGPUComputePassEncoder {
        val open = pass ?: checkNotNull(nedo_wgpuCommandEncoderBeginComputePass(encoder, null)).also { pass = it }
        nedo_wgpuComputePassEncoderSetPipeline(open, (program as NativeProgram).pipeline)
        nedo_wgpuComputePassEncoderSetBindGroup(open, 0u, (bindings as NativeBindings).wgpu, 0u, null)
        return open
    }

    private fun endPass() {
        val open = pass ?: return
        nedo_wgpuComputePassEncoderEnd(open)
        nedo_wgpuComputePassEncoderRelease(open)
        pass = null
    }

    override fun copy(from: GpuBuffer, to: GpuBuffer, bytes: Long, fromOffset: Long, toOffset: Long) {
        endPass()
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
        endPass()
        val commands = checkNotNull(nedo_wgpuCommandEncoderFinish(encoder, null))
        nedo_wgpuQueueSubmit(queue, 1u, alloc<WGPUCommandBufferVar>().also { it.value = commands }.ptr)
        nedo_wgpuCommandBufferRelease(commands)
        nedo_wgpuCommandEncoderRelease(encoder)
    }
}

/** Points [view] to a copy of [value] that lives as long as this scope. */
internal fun MemScope.text(view: WGPUStringView, value: String) {
    val bytes = value.cstr
    view.data = bytes.ptr
    view.length = (bytes.size - 1).convert()
}
