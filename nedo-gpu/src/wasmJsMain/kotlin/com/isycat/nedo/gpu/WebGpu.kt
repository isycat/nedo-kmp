package com.isycat.nedo.gpu

import kotlin.wasm.unsafe.Pointer
import kotlin.wasm.unsafe.UnsafeWasmMemoryApi
import kotlin.wasm.unsafe.wasmMemory
import kotlin.wasm.unsafe.withScopedMemoryAllocator

/**
 * Opens the browser's WebGPU for computing, or with [onProcessor] its stand-in on the processor. [done] is called
 * later with the device, or with null in a browser that has none. Works in a page and in a worker.
 *
 * [onError] is told what WebGPU rejects while the device is used.
 */
public actual fun openGpu(onProcessor: Boolean, onError: (String) -> Unit, done: (Gpu?) -> Unit) {
    val asked = requestAdapter(onProcessor)
    if (asked == null) {
        done(null)
        return
    }
    val refused: (String) -> Unit = {
        onError(it)
        done(null)
    }
    settle(asked, { adapter ->
        if (adapter == null) {
            done(null)
        } else {
            settle(requestDevice(adapter), { device ->
                val opened = checkNotNull(device).unsafeCast<JsDevice>()
                onUncapturedError(opened, onError)
                val largest = largestBuffer(opened).toLong()
                done(WebGpu(opened, "WebGPU (${adapterName(adapter)})", computesOnProcessor(adapter), largest, teamOf(adapter), onError))
            }, refused)
        }
    }, refused)
}

private fun teamOf(adapter: JsAny): Int = teamOf(subgroupSize(adapter, most = false), subgroupSize(adapter, most = true))

/** The browser's WebGPU. */
internal class WebGpu(
    private val device: JsDevice,
    override val name: String,
    override val onProcessor: Boolean,
    override val largestBuffer: Long,
    override val team: Int,
    private val onError: (String) -> Unit,
) : Gpu {
    private val queue = device.queue
    override val sizesItsOwnWork: Boolean = false
    override val halves: Boolean = hasHalves(device)
    override val multipliesBytes: Boolean = multipliesBytes()
    override val workgroupMemory: Int = workgroupMemory(device)
    override val buffersAtOnce: Int = buffersAtOnce(device)

    override fun buffer(label: String, bytes: Long, uniform: Boolean): GpuBuffer {
        require(bytes > 0 && bytes % 4 == 0L) { "a buffer holds a multiple of 4 bytes, not $bytes" }
        return WebBuffer(createBuffer(device, label, bytes.toDouble(), if (uniform) "UNIFORM" else "STORAGE"), bytes)
    }

    override fun write(buffer: GpuBuffer, data: FloatArray, count: Int, offset: Long): Unit =
        writeInts(buffer, count, offset) { data[it].toRawBits() }

    override fun write(buffer: GpuBuffer, data: IntArray, count: Int, offset: Long): Unit = writeInts(buffer, count, offset) { data[it] }

    /** Kotlin's arrays are out of the browser's reach, so they go through linear memory: one call instead of one per number. */
    @OptIn(UnsafeWasmMemoryApi::class)
    private inline fun writeInts(buffer: GpuBuffer, count: Int, offset: Long, value: (Int) -> Int) {
        if (count == 0) return
        require(offset + 4L * count <= buffer.bytes) { "writes past the end of a buffer of ${buffer.bytes} bytes" }
        withScopedMemoryAllocator { memory ->
            val start = memory.allocate(count * Int.SIZE_BYTES)
            for (i in 0 until count) Pointer(start.address + (i * Int.SIZE_BYTES).toUInt()).storeInt(value(i))
            writeBufferFromHere(queue, buffer.js, offset.toDouble(), wasmMemory, start.address.toInt(), count * Int.SIZE_BYTES)
        }
    }

    private val programs = ProgramCache<WebProgram>()

    override fun program(label: String, code: String, entry: String, slots: List<Slot>): GpuProgram =
        programs.get(code, entry, slots) { compile(label, code, entry, slots) }

    private fun compile(label: String, code: String, entry: String, slots: List<Slot>): WebProgram {
        val entries = jsList()
        slots.forEachIndexed { index, slot ->
            val type = when (slot) {
                Slot.READ -> "read-only-storage"
                Slot.WRITE -> "storage"
                Slot.UNIFORM -> "uniform"
            }
            add(entries, layoutEntry(index, type))
        }
        val layout = createBindGroupLayout(device, label, entries)
        return WebProgram(createComputePipeline(device, label, layout, asked(code), entry), layout, slots.size)
    }

    /** [code] with leave to use subgroups if it does. A browser can not tell that all of a team take the same way there. */
    private fun asked(code: String): String =
        if ("subgroup" in code) "enable subgroups;\nrequires subgroup_id;\ndiagnostic(off, subgroup_uniformity);\n$code" else code

    override fun bindings(program: GpuProgram, buffers: List<GpuBuffer>): GpuBindings {
        program as WebProgram
        require(buffers.size == program.slots) { "the program has ${program.slots} slots and was given ${buffers.size} buffers" }
        val entries = jsList()
        buffers.forEachIndexed { index, buffer -> add(entries, boundBuffer(index, buffer.js)) }
        return WebBindings(createBindGroup(device, program.layout, entries))
    }

    override fun encoder(): GpuEncoder = WebEncoder(device.createCommandEncoder(), queue)

    override fun read(buffer: GpuBuffer, count: Int, offset: Long, done: (FloatArray) -> Unit): Unit =
        readInts(buffer, count, offset) { bits -> done(FloatArray(count) { Float.fromBits(bits[it]) }) }

    @OptIn(UnsafeWasmMemoryApi::class)
    override fun readInts(buffer: GpuBuffer, count: Int, offset: Long, done: (IntArray) -> Unit) {
        val bytes = 4L * count
        require(count > 0 && offset + bytes <= buffer.bytes) { "reads past the end of a buffer of ${buffer.bytes} bytes" }
        val copy = createBuffer(device, "read back", bytes.toDouble(), "MAP_READ")
        val encoder = encoder()
        encoder.copy(buffer, WebBuffer(copy, bytes), bytes, offset)
        encoder.submit()
        settle(mapForReading(copy, bytes.toDouble()), {
            val numbers = withScopedMemoryAllocator { memory ->
                val start = memory.allocate(bytes.toInt())
                copyMappedToHere(copy, wasmMemory, start.address.toInt(), bytes.toInt())
                IntArray(count) { Pointer(start.address + (it * Int.SIZE_BYTES).toUInt()).loadInt() }
            }
            copy.unmap()
            copy.destroy()
            done(numbers)
        }, { onError("the GPU could not hand back $bytes bytes: $it") })
    }

    /** The page cannot wait for the GPU: the browser calls back when a read is ready. */
    override fun poll(wait: Boolean): Unit = Unit

    override fun close(): Unit = device.destroy()
}

internal class WebBuffer(val js: JsMemory, override val bytes: Long) : GpuBuffer {
    override fun close(): Unit = js.destroy()
}

internal val GpuBuffer.js: JsMemory get() = (this as WebBuffer).js

/** The browser frees pipelines and bind groups itself once nothing holds them. */
internal class WebProgram(val pipeline: JsAny, val layout: JsAny, val slots: Int) : GpuProgram

internal class WebBindings(val js: JsAny) : GpuBindings {
    override fun close(): Unit = Unit
}

/**
 * Records work for the browser. Runs that follow each other share one compute pass, which costs far less than a pass
 * each: a time step is hundreds of runs.
 */
internal class WebEncoder(private val encoder: JsEncoder, private val queue: JsAny) : GpuEncoder {
    private var pass: JsAny? = null

    override fun run(program: GpuProgram, bindings: GpuBindings, groups: Int, rows: Int) {
        if (groups > 0) dispatch(ready(program, bindings), groups, rows)
    }

    override fun run(program: GpuProgram, bindings: GpuBindings, counts: GpuBuffer, offset: Long): Unit =
        dispatchIndirect(ready(program, bindings), counts.js, offset.toDouble())

    /** The open pass, set up to run [program] on [bindings]. */
    private fun ready(program: GpuProgram, bindings: GpuBindings): JsAny {
        val open = pass ?: beginPass(encoder).also { pass = it }
        setUp(open, (program as WebProgram).pipeline, (bindings as WebBindings).js)
        return open
    }

    private fun endPass() {
        pass?.let { endPass(it) }
        pass = null
    }

    override fun copy(from: GpuBuffer, to: GpuBuffer, bytes: Long, fromOffset: Long, toOffset: Long) {
        endPass()
        copyBuffer(encoder, from.js, fromOffset.toDouble(), to.js, toOffset.toDouble(), bytes.toDouble())
    }

    override fun submit() {
        endPass()
        submit(queue, encoder.finish())
    }
}
