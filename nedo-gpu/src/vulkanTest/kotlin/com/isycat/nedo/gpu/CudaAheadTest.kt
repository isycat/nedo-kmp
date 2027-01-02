package com.isycat.nedo.gpu

import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.sim.Collider
import com.isycat.nedo.sim.Physics
import com.isycat.nedo.sim.SolverSettings
import com.isycat.nedo.sim.Stays
import com.isycat.nedo.sim.Stitches
import com.isycat.nedo.weights.PublishedWeights
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.convert
import kotlinx.cinterop.usePinned
import platform.posix.fclose
import platform.posix.fgetc
import platform.posix.fopen
import platform.posix.fwrite
import kotlin.test.Test
import kotlin.test.assertEquals

/**
 * Whether every program that the library asks CUDA for was made ahead of time, and from the sources as they are. Where it was
 * not, tools/cuda/ahead.sh runs this to make them.
 */
class CudaAheadTest {
    @Test
    fun everyProgramWasMadeAheadOfTime() {
        val wanted = wanted()
        println("the library has ${wanted.size} programs for CUDA")
        val sources = CudaAhead.name(MAKERS.joinToString("") { text("tools/cuda/src/$it") }, "sources")
        asked("NEDO_WRITE_AHEAD")?.let { folder ->
            for ((name, program) in wanted) {
                val made = tool.assembly(program.code, program.entry)
                val lines = made.text.decodeToString().trimEnd('\u0000').lines().filterNot { it.trimStart().startsWith("//") }
                write(
                    "$folder/$name.ptx",
                    "// ${made.workgroup.joinToString(" ")} ${if (made.counted) 1 else 0}\n${lines.joinToString("\n")}",
                )
            }
            return write("$folder/$SOURCES", "$sources\n")
        }
        val told = "programs for CUDA are out of date: run tools/cuda/ahead.sh"
        assertEquals(emptySet(), wanted.keys - CudaAhead.names, "$told. These are missing.")
        assertEquals(emptySet(), CudaAhead.names - wanted.keys, "$told. Nothing asks for these.")
        assertEquals(sources, text("src/vulkanMain/cuda/$SOURCES").trim(), "$told. What makes them has changed.")
    }

    private class Wanted(val code: String, val entry: String)

    /** Every program that cloth and bodies of all kinds have the library ask for, by name. */
    private fun wanted(): Map<String, Wanted> {
        val gpu = Asked()
        gpu.program("condition", CudaGpu.CONDITION, "condition", emptyList())
        // Every mix of four settings that change the programs.
        repeat(1 shl 4) { mix ->
            val (planes, reuse, exact, touches) = List(4) { mix shr it and 1 == 1 }
            val settings = SolverSettings(reuseContacts = reuse, bodyAsPlanes = planes, exactRepeats = exact, selfContact = touches)
            for (body in listOf(null, boxes(1), boxes(2))) solve(gpu, sheet(SMALL, sewn = touches), settings, body)
        }
        // Programs for bodies of more parts differ in the room they have for them.
        for (parts in listOf(16, 64, MOST_PARTS)) solve(gpu, sheet(SMALL, sewn = false), SolverSettings(bodyAsPlanes = true), boxes(parts))
        for (exact in listOf(
            false,
            true,
        )) {
            solve(gpu, sheet(SMALL, sewn = false), SolverSettings(coarse = 2, exactRepeats = exact), boxes(1))
        }
        // Which size of workgroup cloth gets depends on the card: see [Fused].
        for (warps in listOf(2, 4)) solve(gpu, sheet(SMALL, sewn = false), SolverSettings(), null, FusedBy(warps))
        return gpu.programs
    }

    private fun solve(gpu: Gpu, model: ClothModel, settings: SolverSettings, body: Collider?, kind: NetworkKind? = null) {
        val weights = PublishedWeights.load()
        val network = kind ?: NetworkKind.of(weights.width, gpu)
        val motion = body?.let {
            Motion(FloatArray(2 * it.next.size) { at -> it.next[at % it.next.size].toFloat() }, doubleArrayOf(0.0, 1.0))
        }
        val solver = GpuSolver(gpu, model, Physics(), settings, weights, model.positions(), body, network, motion)
        val encoder = gpu.encoder()
        repeat(2) { solver.step(encoder) }
        solver.solveOnly(BooleanArray(model.vertexCount) { it % 2 == 0 })
        solver.step(encoder)
        solver.rest(encoder)
        // Lists that had no room get more, and what pairs held goes on in larger tables.
        solver.makeRoom(Searched(1, MANY_PAIRS, MANY_PAIRS, "no room", 1, holding = MANY_PAIRS), 1)
        val skin = Skin(IntArray(model.vertexCount) { it }, FloatArray(2 * model.vertexCount), IntArray(model.vertexCount))
        GpuView(gpu, solver, skin).close()
        solver.close()
    }

    /** A flat sheet of [side] by [side] vertices, 1 cm apart, which a stitch and a stay hold where it is [sewn]. */
    private fun sheet(side: Int, sewn: Boolean): ClothModel {
        val count = side * side
        val faces = (0 until (side - 1) * (side - 1)).flatMap {
            val v = it / (side - 1) * side + it % (side - 1)
            listOf(v, v + 1, v + side, v + 1, v + side + 1, v + side)
        }
        val rest = place(side)
        if (!sewn) return ClothModel.ofRestMesh(rest, faces.toIntArray())
        val stays = Stays(
            DoubleArray(3 * count) { if (it % 3 == 1) 1.0 else 0.0 },
            DoubleArray(count),
            DoubleArray(count) { 1.0 / count },
            IntArray(count),
            limit = doubleArrayOf(1.0),
            reach = doubleArrayOf(0.01),
        )
        val stitches = Stitches(intArrayOf(count - 1, 0, 1), doubleArrayOf(0.5), 50.0)
        return ClothModel.ofRestMesh(rest, faces.toIntArray(), stitches = stitches, stays = stays)
    }

    private fun ClothModel.positions(): DoubleArray = place(kotlin.math.sqrt(vertexCount.toDouble()).toInt())

    private fun place(side: Int) = DoubleArray(3 * side * side) {
        when (it % 3) {
            0 -> 0.01 * (it / 3 % side)
            1 -> 1.0
            else -> 0.01 * (it / 3 / side)
        }
    }

    /** A body of [parts] boxes in a row. */
    private fun boxes(parts: Int): Collider {
        val quads = intArrayOf(0, 1, 3, 2, 4, 6, 7, 5, 0, 4, 5, 1, 2, 3, 7, 6, 0, 2, 6, 4, 1, 5, 7, 3)
        val positions = DoubleArray(24 * parts) {
            val side = it / 3 % 8 shr it % 3 and 1
            0.05 * side + if (it % 3 == 0) 0.1 * (it / 24) else 0.0
        }
        val faces = (0 until parts).flatMap { box ->
            quads.asList().chunked(4).flatMap { (a, b, c, d) -> listOf(a, c, b, a, d, c).map { it + 8 * box } }
        }
        return Collider(positions, faces.toIntArray())
    }

    /** Only notes what programs it is asked for. All memory reads as zeros. */
    private class Asked : CudaAbilities() {
        val programs = LinkedHashMap<String, Wanted>()
        override val name: String = "nothing"
        override val onProcessor: Boolean = false
        override val largestBuffer: Long = Long.MAX_VALUE

        private class Memory(override val bytes: Long) : GpuBuffer {
            override fun close() = Unit
        }

        private object Program : GpuProgram

        private object Bindings : GpuBindings {
            override fun close() = Unit
        }

        private object Encoder : GpuEncoder {
            override fun run(program: GpuProgram, bindings: GpuBindings, groups: Int, rows: Int) = Unit

            override fun run(program: GpuProgram, bindings: GpuBindings, counts: GpuBuffer, offset: Long) = Unit

            override fun copy(from: GpuBuffer, to: GpuBuffer, bytes: Long, fromOffset: Long, toOffset: Long) = Unit

            override fun submit() = Unit
        }

        override fun buffer(label: String, bytes: Long, uniform: Boolean): GpuBuffer = Memory(bytes)

        override fun write(buffer: GpuBuffer, data: FloatArray, count: Int, offset: Long) = Unit

        override fun write(buffer: GpuBuffer, data: IntArray, count: Int, offset: Long) = Unit

        override fun program(label: String, code: String, entry: String, slots: List<Slot>): GpuProgram {
            val text = CudaCode(code).text
            programs.getOrPut(CudaAhead.name(text, entry)) { Wanted(text, entry) }
            return Program
        }

        override fun bindings(program: GpuProgram, buffers: List<GpuBuffer>): GpuBindings = Bindings

        override fun encoder(): GpuEncoder = Encoder

        override fun read(buffer: GpuBuffer, count: Int, offset: Long, done: (FloatArray) -> Unit): Unit = done(FloatArray(count))

        override fun readInts(buffer: GpuBuffer, count: Int, offset: Long, done: (IntArray) -> Unit): Unit = done(IntArray(count))

        override fun poll(wait: Boolean) = Unit

        override fun close() = Unit
    }

    private fun text(path: String): String {
        val file = checkNotNull(fopen(path, "rb")) { "there is no $path" }
        return generateSequence { fgetc(file).takeIf { it >= 0 }?.toChar() }.filter { it != '\r' }.joinToString("").also { fclose(file) }
    }

    private fun write(path: String, text: String) {
        val bytes = text.encodeToByteArray()
        val file = checkNotNull(fopen(path, "wb")) { "$path can not be written" }
        bytes.usePinned { fwrite(it.addressOf(0), 1u, bytes.size.convert(), file) }
        fclose(file)
    }

    private companion object {
        /** What decides, beside a program's own code, what is made of it. */
        val MAKERS = listOf("compiler.rs", "fused.h", "prelude.h", "translate.rs")
        const val SOURCES = "made-from.txt"
        const val SMALL = 4

        const val MOST_PARTS = 256
        const val MANY_PAIRS = 1 shl 22
    }
}
