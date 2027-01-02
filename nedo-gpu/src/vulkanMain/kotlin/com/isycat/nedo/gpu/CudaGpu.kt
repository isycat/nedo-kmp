package com.isycat.nedo.gpu

import kotlinx.cinterop.ByteVar
import kotlinx.cinterop.COpaquePointer
import kotlinx.cinterop.COpaquePointerVar
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.IntVar
import kotlinx.cinterop.UIntVar
import kotlinx.cinterop.ULongVar
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.alloc
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.allocArrayOf
import kotlinx.cinterop.convert
import kotlinx.cinterop.cstr
import kotlinx.cinterop.free
import kotlinx.cinterop.invoke
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.nativeHeap
import kotlinx.cinterop.ptr
import kotlinx.cinterop.set
import kotlinx.cinterop.toKString
import kotlinx.cinterop.usePinned
import kotlinx.cinterop.value
import platform.posix.memcpy

/**
 * An NVIDIA card through CUDA, or null where there is none or its driver can not do what the library needs: programs for
 * NVIDIA's Ampere cards, such as the RTX 30 series, and later, and graphs with conditional parts, which drivers have from version 550 on.
 *
 * @param driver the library of NVIDIA's driver to use.
 * @param maker what has the programs.
 */
internal fun cudaGpu(driver: String = cudaDriver, maker: CudaMaker = CudaAhead): CudaGpu? {
    val calls = functionsOf(driver)?.let { find -> runCatching { CudaCalls(find) }.getOrNull() }
    val card = calls?.let { runCatching { CudaCard.first(it) }.getOrNull() } ?: return null
    return try {
        CudaGpu(calls, card, maker).also { it.prove() }
    } catch (_: IllegalStateException) {
        calls.release(card.device)
        null
    }
}

internal actual fun nvidiaGpu(): Gpu? = cudaGpu()

/** What CUDA says of a card. */
internal class CudaCard(val device: Int, val name: String, val memory: Long, val cores: Cores) {
    companion object {
        private const val NAME = 256

        // CUdevice_attribute in NVIDIA's cuda.h.
        private const val LANES = 10
        private const val REGISTERS_OF_BLOCK = 12
        private const val PROCESSORS = 16
        private const val FAMILY = 75
        private const val MEMBER = 76
        private const val MOST_SHARED_OF_BLOCK = 97

        /** What no driver tells, but is the same for all cards that [cudaGpu] takes: see NVIDIA's papers on Ampere, Ada and Blackwell. */
        private const val SCHEDULERS = 4
        private const val TEAMS = 32

        /** The families, as CUDA numbers them, whose [Saturation] was compared with timings: Ada, on an RTX 4080. */
        private val CHECKED = setOf(8 to 9)

        /** CUDA puts the fastest first. */
        fun first(calls: CudaCalls): CudaCard = memScoped {
            calls.init(0u).cudaOrFail("start")
            val device = alloc<IntVar>()
            calls.device(device.ptr, 0).cudaOrFail("find a card")
            val name = allocArray<ByteVar>(NAME)
            calls.name(name, NAME, device.value).cudaOrFail("name the card")
            val memory = alloc<ULongVar>()
            calls.total(memory.ptr, device.value).cudaOrFail("size the card's memory")
            CudaCard(device.value, name.toKString(), memory.value.toLong(), cores(calls, device.value))
        }

        /** One workgroup may take all registers of a core, and all it can share but for what the card keeps as a cache. */
        private fun cores(calls: CudaCalls, device: Int): Cores {
            fun told(attribute: Int): Int = memScoped {
                val value = alloc<IntVar>()
                calls.attribute(value.ptr, attribute, device).cudaOrFail("say what the card's processors are like")
                value.value
            }
            return Cores(
                told(PROCESSORS),
                SCHEDULERS,
                told(REGISTERS_OF_BLOCK),
                told(MOST_SHARED_OF_BLOCK),
                TEAMS,
                told(LANES),
                checked = told(FAMILY) to told(MEMBER) in CHECKED,
            )
        }
    }
}

/** A program on the card: [whole] runs a set number of workgroups and [counted] as many as the card has counted. */
internal class CudaProgram(
    val label: String,
    val slots: Int,
    val workgroup: List<Int>,
    val whole: COpaquePointer,
    val counted: COpaquePointer?,
) : GpuProgram {
    fun way(isCounted: Boolean): COpaquePointer =
        if (isCounted) checkNotNull(counted) { "$label cannot run in counted workgroups" } else whole
}

/** An address and a length for each slot of a program, as it takes them. */
internal class CudaBindings(buffers: List<GpuBuffer>) : GpuBindings {
    val table: CPointer<ULongVar> = nativeHeap.allocArray(2 * buffers.size)

    init {
        buffers.forEachIndexed { slot, buffer ->
            table[2 * slot] = (buffer as CudaBuffer).address.convert()
            table[2 * slot + 1] = buffer.bytes.convert()
        }
    }

    override fun close(): Unit = nativeHeap.free(table)
}

internal class CudaBuffer(private val gpu: CudaGpu, val address: Long, override val bytes: Long) : GpuBuffer {
    /** Where [count] bytes lie that start [offset] bytes in. */
    fun at(offset: Long, count: Long): Long {
        require(offset >= 0 && offset + count <= bytes) { "$count bytes from $offset leave a buffer of $bytes" }
        return address + offset
    }

    override fun close(): Unit = gpu.free(this)
}

/**
 * NVIDIA's own way to its cards, and the fastest. The programs are the same as everywhere else, but for the network's, which
 * are written for these cards: see [Fused]. Work that comes again is replayed as a [CudaGraph].
 *
 * CUDA runs everything here in the order it is handed over.
 */
internal class CudaGpu(val calls: CudaCalls, private val card: CudaCard, private val maker: CudaMaker) :
    CudaAbilities(),
    KnownCores {
    override val name: String = "CUDA (${card.name})"
    override val onProcessor: Boolean = false
    override val largestBuffer: Long = card.memory / 2
    override val cores: Cores = card.cores

    val context: COpaquePointer = made("use the card") { calls.retain(it, card.device) }
    val stream: COpaquePointer

    /** Decides about the part of a graph with the handle it gets. */
    val condition: COpaquePointer
    private val modules = ArrayList<COpaquePointer>()
    private val programs = ProgramCache<CudaProgram>()
    private val buffers = HashSet<Long>()

    /** What was handed over once, the latest first, and what the card replays of that which came again. */
    private val seen = ArrayDeque<List<CudaWork>>()
    private val graphs = ArrayDeque<CudaGraph>()

    /** How often work was replayed, and how often handed over piece by piece. */
    var replayed = 0
        private set
    var launched = 0
        private set

    /** For timings: runs every program. Nothing is replayed meanwhile, and nothing launched that a condition leaves out. */
    var watch: ((program: CudaProgram, run: () -> Unit) -> Unit)? = null

    /** Memory of the processor's that the card writes to. Making some takes longer than most reads, so it is used again. */
    private class Landing(val memory: COpaquePointer, val event: COpaquePointer, val bytes: Long)

    private class Reading(val landing: Landing, val take: (COpaquePointer) -> Unit)

    private val landings = ArrayList<Landing>()
    private val reading = ArrayDeque<Reading>()

    init {
        enter()
        stream = made("make a queue") { calls.makeStream(it, 0u) }
        val assembly = checkNotNull(maker.assembly(CONDITION, "condition")) { "the kernel for conditions was not made ahead of time" }
        condition = function(module(assembly), "silk")
    }

    private fun made(what: String, make: (CPointer<COpaquePointerVar>) -> Int): COpaquePointer = memScoped {
        val made = alloc<COpaquePointerVar>()
        make(made.ptr).cudaOrFail(what)
        made.value!!
    }

    /** CUDA keeps for every thread what card it uses, and an app may call from any. */
    private fun enter(): Unit = calls.setCurrent(context).cudaOrFail("use the card here")

    /** Runs a graph with a conditional part, which is the most that is asked of a driver. */
    fun prove() {
        val numbers = buffer("numbers", 2L * Int.SIZE_BYTES) as CudaBuffer
        write(numbers, intArrayOf(1, 0), 2, 0)
        val to = numbers.address + Int.SIZE_BYTES
        val graph = CudaGraph(this, listOf(CudaWork.If(numbers.address), CudaWork.Copy(numbers.address, to, 4L), CudaWork.EndIf))
        graph.launch()
        poll(wait = true)
        check(number(to) == 1u) { "the card did not do what a condition asked for" }
        graph.close()
        numbers.close()
    }

    private fun number(address: Long): UInt = memScoped {
        val number = alloc<UIntVar>()
        calls.readNow(number.ptr, address.convert(), 4u).cudaOrFail("read a number")
        number.value
    }

    private fun module(assembly: CudaAssembly): COpaquePointer =
        assembly.text.usePinned { text -> made("load a program") { calls.load(it, text.addressOf(0)) } }.also { modules += it }

    private fun function(module: COpaquePointer, name: String): COpaquePointer =
        memScoped { made("find a program's way in") { calls.function(it, module, name.cstr.ptr) } }

    override fun buffer(label: String, bytes: Long, uniform: Boolean): GpuBuffer = memScoped {
        enter()
        val address = alloc<ULongVar>()
        calls.allocate(address.ptr, bytes.convert()).cudaOrFail("find $bytes bytes for the $label")
        calls.fill(address.value, 0u, bytes.convert(), stream).cudaOrFail("clear memory")
        buffers += address.value.toLong()
        CudaBuffer(this@CudaGpu, address.value.toLong(), bytes)
    }

    /** Frees [buffer] once the work that uses it has run, and forgets graphs, which may use it too. */
    fun free(buffer: CudaBuffer) {
        if (!buffers.remove(buffer.address)) return
        enter()
        calls.waitFor(stream).cudaOrFail("finish")
        forget()
        calls.free(buffer.address.convert()).cudaOrFail("free memory")
    }

    private fun forget() {
        seen.clear()
        graphs.forEach { it.close() }
        graphs.clear()
    }

    override fun write(buffer: GpuBuffer, data: FloatArray, count: Int, offset: Long) {
        if (count > 0) data.usePinned { write(buffer, it.addressOf(0), count, offset) }
    }

    override fun write(buffer: GpuBuffer, data: IntArray, count: Int, offset: Long) {
        if (count > 0) data.usePinned { write(buffer, it.addressOf(0), count, offset) }
    }

    /** CUDA copies ordinary memory aside before it returns. */
    private fun write(buffer: GpuBuffer, data: COpaquePointer, count: Int, offset: Long) {
        enter()
        val bytes = Int.SIZE_BYTES * count.toLong()
        calls.write((buffer as CudaBuffer).at(offset, bytes).convert(), data, bytes.convert(), stream).cudaOrFail("write")
    }

    override fun program(label: String, code: String, entry: String, slots: List<Slot>): GpuProgram = programs.get(code, entry, slots) {
        enter()
        val asked = CudaCode(code)
        val assembly = checkNotNull(maker.assembly(asked.text, entry)) {
            "$entry was not made for CUDA ahead of time. Programs of one's own, and networks of other shapes, need another way to the GPU"
        }
        val module = module(assembly)
        for ((name, number) in asked.numbers) give(module, name, number)
        CudaProgram(
            label,
            slots.size,
            assembly.workgroup,
            function(module, "silk"),
            if (assembly.counted) function(module, "nedo_counted") else null,
        )
    }

    /** The driver has made the program for this very card, so it tells better than numbers kept beside the program would. */
    override fun footprint(program: GpuProgram): Footprint {
        program as CudaProgram
        enter()
        fun told(attribute: Int): Int = memScoped {
            val value = alloc<IntVar>()
            calls.functionAttribute(value.ptr, attribute, program.whole).cudaOrFail("say what ${program.label} takes up")
            value.value
        }
        return Footprint(told(REGISTERS), told(SHARED), program.workgroup.reduce(Int::times))
    }

    /** Sets a number of a loaded program. One that it does not use is not there. */
    private fun give(module: COpaquePointer, name: String, number: Int): Unit = memScoped {
        val address = alloc<ULongVar>()
        val code = calls.global(address.ptr, null, module, name.cstr.ptr)
        if (code == NOT_FOUND) return
        code.cudaOrFail("find $name")
        val value = alloc<IntVar>()
        value.value = number
        calls.writeNow(address.value, value.ptr, Int.SIZE_BYTES.convert()).cudaOrFail("set $name")
    }

    override fun bindings(program: GpuProgram, buffers: List<GpuBuffer>): GpuBindings {
        program as CudaProgram
        require(buffers.size == program.slots) { "the program has ${program.slots} slots and was given ${buffers.size} buffers" }
        return CudaBindings(buffers)
    }

    override fun encoder(): GpuEncoder = Encoder()

    /** Hands work to the card when it is submitted, since what is written meanwhile comes first. */
    private inner class Encoder : GpuEncoder {
        private val work = ArrayList<CudaWork>()

        override fun run(program: GpuProgram, bindings: GpuBindings, groups: Int, rows: Int) {
            if (groups > 0) work += CudaWork.Run(program as CudaProgram, bindings as CudaBindings, groups, rows, 0)
        }

        override fun run(program: GpuProgram, bindings: GpuBindings, counts: GpuBuffer, offset: Long) {
            val there = (counts as CudaBuffer).at(offset, COUNTS)
            work += CudaWork.Run(program as CudaProgram, bindings as CudaBindings, 0, 0, there)
        }

        override fun onlyIf(flag: GpuBuffer, offset: Long, work: () -> Unit) {
            this.work += CudaWork.If((flag as CudaBuffer).at(offset, Int.SIZE_BYTES.toLong()))
            work()
            this.work += CudaWork.EndIf
        }

        override fun copy(from: GpuBuffer, to: GpuBuffer, bytes: Long, fromOffset: Long, toOffset: Long) {
            work += CudaWork.Copy((from as CudaBuffer).at(fromOffset, bytes), (to as CudaBuffer).at(toOffset, bytes), bytes)
        }

        override fun submit() {
            enter()
            if (watch == null && replay(work)) {
                replayed++
            } else {
                work.fold(emptyList(), ::launch)
                launched++
            }
        }
    }

    /**
     * How many blocks of a program to launch. Those of counted work take turns at its workgroups, so there are as many as the
     * card can work on at once.
     */
    fun blocks(run: CudaWork.Run): List<Int> = when {
        run.counts == 0L -> listOf(run.groups, run.rows, 1)
        run.program.workgroup.all { it == 1 } -> ONE
        else -> {
            val lanes = run.program.workgroup.reduce { all, axis -> all * axis }
            listOf(card.cores.count * (LANES_AT_ONCE / lanes).coerceIn(1, GROUPS_AT_ONCE), 1, 1)
        }
    }

    /**
     * Hands one [piece] over by itself, under [conditions], each of which holds or not, and gives those the next is under. Some
     * work is right only where its condition holds, such as the proposals after a hard hit, so the card is waited for to tell.
     */
    private fun launch(conditions: List<Boolean>, piece: CudaWork): List<Boolean> = when (piece) {
        is CudaWork.If -> conditions + (false !in conditions && holds(piece.flag))
        is CudaWork.EndIf -> conditions.dropLast(1)
        is CudaWork.Copy -> conditions.also {
            if (false !in it) calls.copy(piece.to.convert(), piece.from.convert(), piece.bytes.convert(), stream).cudaOrFail("copy")
        }
        is CudaWork.Run -> conditions.also {
            if (false !in it) watch?.invoke(piece.program) { launch(piece) } ?: launch(piece)
        }
    }

    private fun holds(flag: Long): Boolean {
        calls.waitFor(stream).cudaOrFail("finish")
        return number(flag) != 0u
    }

    private fun launch(run: CudaWork.Run): Unit = memScoped {
        val (x, y, z) = blocks(run).map { it.toUInt() }
        val (a, b, c) = run.program.workgroup.map { it.toUInt() }
        val counts = alloc<ULongVar>()
        counts.value = run.counts.convert()
        val parameters = allocArrayOf<COpaquePointer>(run.bindings.table, counts.ptr)
        val way = run.program.way(run.counts != 0L)
        calls.launch(way, x, y, z, a, b, c, 0u, stream, parameters, null).cudaOrFail("run ${run.program.label}")
    }

    /**
     * Has the card replay [work] if it came before, or if it is long: making a graph of it then takes less time than launching its
     * pieces one by one. Says whether it did.
     */
    private fun replay(work: List<CudaWork>): Boolean {
        val known = graphs.indexOfFirst { it.work == work }
        if (known < 0 && work.size < LONG && !seen.remove(work)) {
            seen.addFirst(work)
            if (seen.size > REMEMBERED) seen.removeLast()
            return false
        }
        // The latest is the likeliest to come again.
        val graph = if (known < 0) CudaGraph(this, work) else graphs.removeAt(known)
        graphs.addFirst(graph)
        graph.launch()
        if (graphs.size > REMEMBERED) {
            calls.waitFor(stream).cudaOrFail("finish")
            graphs.removeLast().close()
        }
        return true
    }

    override fun read(buffer: GpuBuffer, count: Int, offset: Long, done: (FloatArray) -> Unit): Unit =
        start(buffer, count, offset) { data ->
            done(FloatArray(count).also { numbers -> numbers.usePinned { memcpy(it.addressOf(0), data, (4L * count).convert()) } })
        }

    override fun readInts(buffer: GpuBuffer, count: Int, offset: Long, done: (IntArray) -> Unit): Unit =
        start(buffer, count, offset) { data ->
            done(IntArray(count).also { numbers -> numbers.usePinned { memcpy(it.addressOf(0), data, (4L * count).convert()) } })
        }

    private fun start(buffer: GpuBuffer, count: Int, offset: Long, take: (COpaquePointer) -> Unit) {
        enter()
        val bytes = Int.SIZE_BYTES * count.toLong()
        val from = (buffer as CudaBuffer).at(offset, bytes)
        val landing = landings.firstOrNull { it.bytes == bytes }?.also { landings.remove(it) } ?: Landing(
            made("find memory to read into") { calls.allocateHost(it, bytes.convert()) },
            made("make an event") { calls.makeEvent(it, UNTIMED) },
            bytes,
        )
        calls.read(landing.memory, from.convert(), bytes.convert(), stream).cudaOrFail("read")
        calls.record(landing.event, stream).cudaOrFail("note the end of a read")
        reading.addLast(Reading(landing, take))
    }

    override fun poll(wait: Boolean) {
        enter()
        if (wait) calls.waitFor(stream).cudaOrFail("finish")
        // Taking one can start more of them, which are for the next time.
        repeat(reading.size) {
            val first = reading.first()
            val code = calls.query(first.landing.event)
            if (code == NOT_READY) return
            code.cudaOrFail("go on")
            reading.removeFirst()
            first.take(first.landing.memory)
            landings += first.landing
            if (landings.size > SPARE) drop(landings.removeAt(0))
        }
    }

    private fun drop(landing: Landing) {
        calls.destroyEvent(landing.event)
        calls.freeHost(landing.memory)
    }

    override fun close() {
        enter()
        calls.waitFor(stream)
        forget()
        (landings + reading.map { it.landing }).forEach(::drop)
        buffers.forEach { calls.free(it.convert()) }
        modules.forEach { calls.unload(it) }
        calls.destroyStream(stream)
        calls.release(card.device)
    }

    companion object {
        /** What asks a [CudaMaker] for [condition]. */
        const val CONDITION = "// condition"

        /** Bytes of the three numbers that say how many workgroups there are. */
        private const val COUNTS = 12L
        private const val NOT_READY = 600
        private const val NOT_FOUND = 500

        // CUfunction_attribute in NVIDIA's cuda.h.
        private const val SHARED = 1
        private const val REGISTERS = 4

        /** An event that no time is taken by, which costs less. */
        private const val UNTIMED = 2u

        /** How much work is remembered to see whether it comes again, and how much of it as graphs. */
        private const val REMEMBERED = 8

        /** From how many pieces on work is made a graph of the first time it comes. Time steps have hundreds each. */
        private const val LONG = 200

        /** How much memory for reads is kept, in pieces. */
        private const val SPARE = 8

        /** Lanes that one of the card's processors keeps on their way at once, as the NeDO reference reckons, and the most workgroups. */
        private const val LANES_AT_ONCE = 1536
        private const val GROUPS_AT_ONCE = 32
        private val ONE = listOf(1, 1, 1)
    }
}
