package com.isycat.nedo.gpu

import com.isycat.nedo.gpu.cuda.NedoCudaElapsed
import kotlinx.cinterop.ByteVar
import kotlinx.cinterop.CFunction
import kotlinx.cinterop.COpaquePointer
import kotlinx.cinterop.COpaquePointerVar
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.FloatVar
import kotlinx.cinterop.IntVar
import kotlinx.cinterop.MemScope
import kotlinx.cinterop.ULongVar
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.alloc
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.convert
import kotlinx.cinterop.cstr
import kotlinx.cinterop.free
import kotlinx.cinterop.get
import kotlinx.cinterop.invoke
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.nativeHeap
import kotlinx.cinterop.ptr
import kotlinx.cinterop.reinterpret
import kotlinx.cinterop.set
import kotlinx.cinterop.toKString
import kotlinx.cinterop.usePinned
import kotlinx.cinterop.value
import platform.posix.memcpy

/** Where `cargo build --release` in tools/cuda leaves the library, seen from this module's directory. */
internal expect val cudaTool: String

/** The library of tools/cuda, which makes programs for CUDA and can work them on the processor. */
internal val tool: CudaTool by lazy {
    val path = asked("NEDO_CUDA") ?: cudaTool
    CudaTool(checkNotNull(functionsOf(path)) { "there is no library at $path" }, "${path.substringBeforeLast('/', ".")}/programs")
}

/** The library's way to a card, with what was not made ahead of time made now: programs that only tests have. */
internal actual fun testedCuda(onProcessor: Boolean): Gpu? {
    if (onProcessor) return tool.open()?.let { ProcessorCuda(tool, it) }
    val driver = asked("NEDO_LIBCUDA") ?: cudaDriver
    // A stand-in for the driver runs only what its own stand-in for the compiler makes.
    val ahead = CudaAhead.takeIf { asked("NEDO_AHEAD") != "off" }
    return cudaGpu(driver) { code, entry ->
        val made = ahead?.assembly(code, entry) ?: tool.assembly(code, entry)
        if (SeveralNetworks.WITHOUT_CORES in code) withoutCores(made) else made
    }
}

/** [made] with every product of the matrix cores replaced by a few plain instructions that read and write the same numbers. */
private fun withoutCores(made: CudaAssembly): CudaAssembly {
    val product = Regex("""mma\.sync\S+ \{([^}]*)\}, \{([^}]*)\}, \{([^}]*)\}, \{[^}]*\};""")
    val text = product.replace(made.text.decodeToString()) { found ->
        val (sums, states, weights) = found.groupValues.drop(1).map { it.split(", ") }
        (sums.zip(states) + sums.zip(weights)).joinToString("\n") { (sum, number) -> "xor.b32 $sum, $sum, $number;" }
    }
    return CudaAssembly(text.encodeToByteArray(), made.workgroup, made.counted)
}

internal actual fun replays(gpu: Gpu): String? =
    (gpu as? CudaGpu)?.let { "CUDA: ${it.replayed} pieces of work replayed as graphs, ${it.launched} handed over piece by piece" }

internal actual fun clockedElsewhere(gpu: Gpu, shown: Gpu): ClockedGpu? = when (gpu) {
    is CudaGpu -> ClockedCuda(gpu, shown)
    is ProcessorCuda -> ClockedProcessor(gpu, shown)
    is VulkanGpu -> ClockedVulkan(gpu, shown)
    else -> null
}

private typealias Text = CPointer<ByteVar>

/** The functions of the library in tools/cuda, which says what each does. */
internal class CudaTool(private val library: (String) -> COpaquePointer?, private val kept: String) : CudaMaker {
    private val open = find<(Text) -> COpaquePointer?>("open")
    private val assembly = find<(Text, Text, Text, CPointer<IntVar>) -> Text?>("assembly")
    val close = find<(COpaquePointer) -> Unit>("close")
    val error = find<(COpaquePointer) -> Text?>("error")
    val name = find<(COpaquePointer) -> Text>("name")
    val freeText = find<(Text) -> Unit>("free_text")
    val memory = find<(COpaquePointer) -> Long>("memory")
    val buffer = find<(COpaquePointer, Long) -> Long>("buffer")
    val free = find<(COpaquePointer, Long) -> Unit>("free")
    val write = find<(COpaquePointer, Long, COpaquePointer, Long) -> Unit>("write")
    val copy = find<(COpaquePointer, Long, Long, Long) -> Unit>("copy")
    val program = find<(COpaquePointer, Text, Text, Text) -> Int>("program")
    val run = find<(COpaquePointer, Int, COpaquePointer, Int, Int, Int) -> Unit>("run")
    val runCounted = find<(COpaquePointer, Int, COpaquePointer, Int, Long) -> Unit>("run_counted")
    val beginIf = find<(COpaquePointer, Long) -> Unit>("begin_if")
    val endIf = find<(COpaquePointer) -> Unit>("end_if")
    val submit = find<(COpaquePointer) -> Unit>("submit")
    val read = find<(COpaquePointer, Long, Long) -> COpaquePointer?>("read")
    val arrived = find<(COpaquePointer, COpaquePointer) -> COpaquePointer?>("arrived")
    val doneWith = find<(COpaquePointer, COpaquePointer) -> Unit>("done_with")
    val wait = find<(COpaquePointer) -> Unit>("wait")
    val time = find<(COpaquePointer, Boolean) -> Unit>("time")
    val times = find<(COpaquePointer) -> Text>("times")

    private fun <F : Function<*>> find(name: String): CPointer<CFunction<F>> =
        checkNotNull(library("nedo_cuda_$name")) { "the CUDA library has no $name" }.reinterpret()

    /** [text], which the library made, freed. */
    fun taken(text: Text): String = text.toKString().also { freeText(text) }

    /** The processor, to run programs on, or null where it has no compiler for them. */
    fun open(): COpaquePointer? = memScoped { open(kept.cstr.ptr) }

    /** Made with NVIDIA's compiler, which NEDO_NVRTC says where to find. */
    override fun assembly(code: String, entry: String): CudaAssembly = memScoped {
        val about = allocArray<IntVar>(AXES + 1)
        val text = assembly(kept.cstr.ptr, code.cstr.ptr, entry.cstr.ptr, about)
        val made = taken(checkNotNull(text) { "$entry could not be made for CUDA" })
        CudaAssembly(made.encodeToByteArray() + 0, List(AXES) { about[it] }, about[AXES] == 1)
    }

    private companion object {
        const val AXES = 3
    }
}

/** The programs written for CUDA worked by the processor, to check them where there is no card. */
private class ProcessorCuda(private val calls: CudaTool, private val device: COpaquePointer) : CudaAbilities() {
    override val name: String = calls.taken(calls.name(device))
    override val onProcessor: Boolean = true
    override val largestBuffer: Long = calls.memory(device) / 2

    /** WGSL's own way of asking for them, which the processor works slowly. */
    override val matrixCores: Set<Int> = if (asked("NEDO_CORES") == "on") setOf(16, 32) else emptySet()

    private class Memory(private val gpu: ProcessorCuda, val address: Long, override val bytes: Long) : GpuBuffer {
        override fun close(): Unit = gpu.calls.free(gpu.device, address)
    }

    private class Program(val number: Int, val slots: Int) : GpuProgram

    /** An address and a length for each slot. */
    private class Bindings(val table: CPointer<ULongVar>, val slots: Int) : GpuBindings {
        override fun close(): Unit = nativeHeap.free(table)
    }

    private class Reading(val read: COpaquePointer, val take: (COpaquePointer) -> Unit)

    private val programs = ProgramCache<Program>()
    private val reading = ArrayDeque<Reading>()

    private fun check() {
        calls.error(device)?.let { error("CUDA: ${it.toKString()}") }
    }

    override fun buffer(label: String, bytes: Long, uniform: Boolean): GpuBuffer =
        Memory(this, calls.buffer(device, bytes), bytes).also { check() }

    override fun write(buffer: GpuBuffer, data: FloatArray, count: Int, offset: Long) {
        if (count > 0) data.usePinned { write(buffer, it.addressOf(0), count, offset) }
    }

    override fun write(buffer: GpuBuffer, data: IntArray, count: Int, offset: Long) {
        if (count > 0) data.usePinned { write(buffer, it.addressOf(0), count, offset) }
    }

    private fun write(buffer: GpuBuffer, data: COpaquePointer, count: Int, offset: Long) {
        calls.write(device, place(buffer, offset, Int.SIZE_BYTES * count.toLong()), data, Int.SIZE_BYTES * count.toLong())
    }

    private fun place(buffer: GpuBuffer, offset: Long, bytes: Long): Long {
        require(offset >= 0 && offset + bytes <= buffer.bytes) { "$bytes bytes from $offset leave a buffer of ${buffer.bytes}" }
        return (buffer as Memory).address + offset
    }

    override fun program(label: String, code: String, entry: String, slots: List<Slot>): GpuProgram = programs.get(code, entry, slots) {
        val number = memScoped { calls.program(device, text(entry), text(code), text(entry)) }
        check()
        Program(number, slots.size)
    }

    private fun MemScope.text(text: String): Text = text.cstr.getPointer(this)

    override fun bindings(program: GpuProgram, buffers: List<GpuBuffer>): GpuBindings {
        program as Program
        require(buffers.size == program.slots) { "the program has ${program.slots} slots and was given ${buffers.size} buffers" }
        val table = nativeHeap.allocArray<ULongVar>(2 * buffers.size)
        buffers.forEachIndexed { slot, buffer ->
            table[2 * slot] = (buffer as Memory).address.convert()
            table[2 * slot + 1] = buffer.bytes.convert()
        }
        return Bindings(table, buffers.size)
    }

    override fun encoder(): GpuEncoder = Encoder()

    /** Hands work to the card when it is submitted, since what is written meanwhile comes first. */
    private inner class Encoder : GpuEncoder {
        private val work = ArrayList<() -> Unit>()

        override fun run(program: GpuProgram, bindings: GpuBindings, groups: Int, rows: Int) {
            bindings as Bindings
            if (groups > 0) work.add { calls.run(device, (program as Program).number, bindings.table, bindings.slots, groups, rows) }
        }

        override fun run(program: GpuProgram, bindings: GpuBindings, counts: GpuBuffer, offset: Long) {
            bindings as Bindings
            val there = place(counts, offset, COUNTS)
            work.add { calls.runCounted(device, (program as Program).number, bindings.table, bindings.slots, there) }
        }

        override fun onlyIf(flag: GpuBuffer, offset: Long, work: () -> Unit) {
            val there = place(flag, offset, Int.SIZE_BYTES.toLong())
            this.work.add { calls.beginIf(device, there) }
            work()
            this.work.add { calls.endIf(device) }
        }

        override fun copy(from: GpuBuffer, to: GpuBuffer, bytes: Long, fromOffset: Long, toOffset: Long) {
            val (here, there) = place(from, fromOffset, bytes) to place(to, toOffset, bytes)
            work.add { calls.copy(device, here, there, bytes) }
        }

        override fun submit() {
            work.forEach { it() }
            calls.submit(device)
            check()
        }
    }

    override fun read(buffer: GpuBuffer, count: Int, offset: Long, done: (FloatArray) -> Unit): Unit =
        start(buffer, count, offset) { data ->
            done(
                FloatArray(count).also { numbers ->
                    numbers.usePinned { memcpy(it.addressOf(0), data, (Int.SIZE_BYTES * count).convert()) }
                },
            )
        }

    override fun readInts(buffer: GpuBuffer, count: Int, offset: Long, done: (IntArray) -> Unit): Unit =
        start(buffer, count, offset) { data ->
            done(
                IntArray(count).also { numbers ->
                    numbers.usePinned { memcpy(it.addressOf(0), data, (Int.SIZE_BYTES * count).convert()) }
                },
            )
        }

    private fun start(buffer: GpuBuffer, count: Int, offset: Long, take: (COpaquePointer) -> Unit) {
        val bytes = Int.SIZE_BYTES * count.toLong()
        val read = calls.read(device, place(buffer, offset, bytes), bytes)
        check()
        reading.add(Reading(checkNotNull(read), take))
    }

    override fun poll(wait: Boolean) {
        if (wait) calls.wait(device)
        check()
        // Taking one can start more of them, which are for the next time.
        repeat(reading.size) {
            val first = reading.first()
            val data = calls.arrived(device, first.read) ?: return check()
            reading.removeFirst()
            first.take(data)
            calls.doneWith(device, first.read)
        }
    }

    fun time(on: Boolean): Unit = calls.time(device, on)

    fun times(): String = calls.taken(calls.times(device))

    override fun close(): Unit = calls.close(device)

    private companion object {
        /** Bytes of the three numbers that say how many workgroups there are. */
        const val COUNTS = 12L
    }
}

/** Adds up times as they come. */
private class ClockedProcessor(private val gpu: ProcessorCuda, shown: Gpu) : ClockedGpu(shown) {
    private val shares = LinkedHashMap<String, Share>()

    override var on: Boolean = false
        set(value) {
            if (value == field) return
            if (!value) add()
            gpu.time(value)
            field = value
        }

    override suspend fun costs(): List<Share> {
        if (on) add()
        return shares.values.sortedByDescending { it.time }
    }

    private fun add() {
        for (line in gpu.times().lines().filter { it.isNotEmpty() }) {
            val (time, runs, name) = line.split(' ', limit = 3)
            val share = shares.getOrPut(name) { Share(name) }
            share.time += time.toDouble()
            share.runs += runs.toInt()
            share.worked = share.runs
        }
    }
}

/** Times come from two events around every run. The runs follow each other anyway: CUDA runs a stream in order. */
private class ClockedCuda(private val gpu: CudaGpu, shown: Gpu) : ClockedGpu(shown) {
    private class Timed(val name: String, val before: COpaquePointer, val after: COpaquePointer)

    private val elapsed: NedoCudaElapsed = gpu.calls.call("EventElapsedTime")
    private val timed = ArrayList<Timed>()
    private val shares = LinkedHashMap<String, Share>()

    /** How long a program that does nothing takes between two events, ms, which is left out of all times. */
    private val nothing: Double by lazy {
        List(EMPTY_RUNS) { between(event(), event()) }.sorted()[EMPTY_RUNS / 2]
    }

    override var on: Boolean = false
        set(value) {
            if (value == field) return
            if (!value) add()
            gpu.watch = if (value) ::time else null
            field = value
        }

    private fun time(program: CudaProgram, run: () -> Unit) {
        val before = event()
        run()
        timed += Timed(program.label, before, event())
    }

    private fun event(): COpaquePointer = memScoped {
        val event = alloc<COpaquePointerVar>()
        gpu.calls.makeEvent(event.ptr, 0u).cudaOrFail("make an event")
        gpu.calls.record(event.value, gpu.stream).cudaOrFail("note the time")
        event.value!!
    }

    /** Milliseconds between two events, which are then forgotten. */
    private fun between(before: COpaquePointer, after: COpaquePointer): Double = memScoped {
        gpu.calls.waitFor(gpu.stream).cudaOrFail("finish")
        val milliseconds = alloc<FloatVar>()
        elapsed(milliseconds.ptr, before, after).cudaOrFail("tell the time")
        gpu.calls.destroyEvent(before)
        gpu.calls.destroyEvent(after)
        milliseconds.value.toDouble()
    }

    override suspend fun costs(): List<Share> {
        if (on) add()
        return shares.values.sortedByDescending { it.time }
    }

    private fun add() {
        for (run in timed) {
            val share = shares.getOrPut(run.name) { Share(run.name) }
            val time = between(run.before, run.after) - nothing
            share.time += NANOSECONDS * maxOf(time, 0.0)
            share.runs++
            share.worked++
        }
        timed.clear()
    }

    private companion object {
        const val EMPTY_RUNS = 64
        const val NANOSECONDS = 1e6
    }
}
