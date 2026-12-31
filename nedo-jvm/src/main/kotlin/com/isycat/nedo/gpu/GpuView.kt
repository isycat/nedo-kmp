package com.isycat.nedo.gpu

import java.lang.foreign.Arena
import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout.JAVA_INT

/**
 * How cloth is drawn: the vertices a renderer draws, which may be more than the solver's. A welded seam is one
 * vertex of the solver and a drawn vertex on each side of it, each with its own place in the pattern.
 *
 * @property vertexOf for each drawn vertex, the vertex of the solver it stands for.
 * @property uv two texture coordinates per drawn vertex: its place in the pattern, so that prints follow the grain.
 * @property colours one colour per drawn vertex: red in the lowest byte, then green, blue and alpha.
 */
public class Skin(public val vertexOf: IntArray, public val uv: FloatArray, public val colours: IntArray) {
    init {
        require(uv.size == 2 * vertexOf.size && colours.size == vertexOf.size) {
            "${vertexOf.size} drawn vertices were given ${uv.size / 2} texture coordinates and ${colours.size} colours"
        }
    }
}

/**
 * What is shown of the cloth a [GpuSolver] works on: its vertices in the layout a renderer draws, kept up to date in
 * memory outside the Java heap, which a renderer reads without copying.
 *
 * A vertex is [VERTEX_BYTES] bytes: the position as three floats, at 12 the normal folded onto an octahedron as two signed
 * 16-bit numbers, at 20 the colour as four bytes, and at 24 the texture coordinates as two floats. Positions and normals
 * are the 16 bytes that change, and only they cross from the GPU when the cloth is shown again.
 */
public class GpuView(gpu: Gpu, solver: GpuSolver, skin: Skin) : AutoCloseable {
    private val gpu = gpu.opened

    /** How many vertices are drawn. */
    public val vertexCount: Int = skin.vertexOf.size
    private val handle = lending { arena ->
        val vertexOf = arena.copyOf(skin.vertexOf)
        val uv = arena.copyOf(skin.uv)
        val colours = arena.copyOf(skin.colours)
        val address = native {
            Native.viewOpen.invoke(this.gpu.pointer, solver.pointer, vertexOf, uv, colours, vertexCount, it) as MemorySegment
        }
        Handle(this.gpu, "view", address, before = { vertices.close() })
    }

    /** The drawn vertices, [VERTEX_BYTES] each, where the native library writes them. */
    public val vertices: SharedMemory =
        SharedMemory(native { Native.viewVertices.invoke(handle.pointer, it) as MemorySegment }, VERTEX_BYTES * vertexCount)

    /** How many times the vertices are yet to be written, and whether the view is to be closed after that. */
    private var underWay = 0
    private val answers = Answers { }
    private var closing = false

    /**
     * Brings [vertices] up to date with the steps the solver has been handed so far, and calls [done] once they are:
     * later, from [Gpu.poll].
     *
     * What is shown may lie between two solved states or ahead of the last, which smooths what the eye sees when
     * the screen is drawn more often than the cloth is solved. It never reaches the solve.
     *
     * @param back the share of the way back to the state before the last step, from 0 to 1: blending from 1 down to
     * 0 between two steps shows the cloth moving smoothly, one step late.
     * @param ahead how many seconds each vertex is carried on by its velocity: it shows the cloth without that
     * delay, and can overshoot.
     */
    public fun show(back: Double = 0.0, ahead: Double = 0.0, done: () -> Unit) {
        check(!closing) { "the view is closed" }
        gpu.ask(
            answers,
            call = { _, arrived -> native { Native.viewShow.invoke(handle.pointer, back, ahead, arrived, it) } },
            done = {
                underWay--
                if (closing && underWay == 0) handle.close()
                done()
            },
        )
        underWay++
    }

    /** Takes [vertices] away at once. The native library keeps their memory until nothing is on its way there any more. */
    override fun close() {
        closing = true
        vertices.close()
        if (underWay == 0) handle.close()
    }

    public companion object {
        /** The size of a drawn vertex, and where its colour and its texture coordinates are in it, in bytes. */
        public const val VERTEX_BYTES: Int = 48
        public const val COLOUR_AT: Int = 20
        public const val UV_AT: Int = 24
    }
}

/**
 * Memory outside the Java heap that the library fills and a renderer reads through [segment], or through [address] in native
 * code, without copying it first. It is [bytes] long, and is gone once it is closed: reading the segment then throws.
 */
public class SharedMemory private constructor(public val bytes: Int, private val arena: Arena, public val segment: MemorySegment) :
    AutoCloseable {
    private constructor(bytes: Int, arena: Arena) : this(bytes, arena, arena.allocate(bytes.toLong(), ALIGNMENT))

    /** Memory of its own, which starts out as zeros. */
    public constructor(bytes: Int) : this(bytes.also(::requireWords), Arena.ofShared())

    private constructor(start: MemorySegment, bytes: Int, arena: Arena) : this(bytes, arena, start.reinterpret(bytes.toLong(), arena, null))

    /** The [bytes] from [start], which the native library frees. */
    internal constructor(start: MemorySegment, bytes: Int) : this(start, bytes, Arena.ofShared())

    /** Where the memory starts, for native code such as a graphics API. */
    public val address: Long get() = segment.address()

    /**
     * Writes [words] as records of [record] 32-bit numbers each: one record every [stride] bytes, the first of them
     * [offset] bytes in. Stride and offset are multiples of four.
     */
    public fun scatter(words: IntArray, record: Int, stride: Int, offset: Int = 0) {
        requireRecords(record, stride, offset)
        for (r in 0 until words.size / record) {
            MemorySegment.copy(words, r * record, segment, JAVA_INT, offset + r.toLong() * stride, record)
        }
    }

    /** Reads [count] records back, as [scatter] wrote them. */
    public fun gather(count: Int, record: Int, stride: Int, offset: Int = 0): IntArray {
        requireRecords(record, stride, offset)
        val words = IntArray(count * record)
        for (r in 0 until count) MemorySegment.copy(segment, JAVA_INT, offset + r.toLong() * stride, words, r * record, record)
        return words
    }

    override fun close() {
        if (segment.scope().isAlive) arena.close()
    }

    private companion object {
        const val ALIGNMENT = 16L

        fun requireWords(bytes: Int) {
            require(bytes > 0 && bytes % Int.SIZE_BYTES == 0) { "$bytes bytes are not a multiple of four" }
        }

        fun requireRecords(record: Int, stride: Int, offset: Int) {
            require(stride % Int.SIZE_BYTES == 0 && offset % Int.SIZE_BYTES == 0 && offset >= 0) {
                "a stride of $stride and an offset of $offset bytes are not both multiples of four"
            }
            require(record >= 1 && record * Int.SIZE_BYTES <= stride) { "records of $record numbers do not fit a stride of $stride bytes" }
        }
    }
}
