package com.isycat.nedo.gpu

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
 * memory the renderer reads without copying. The library's GPU works the vertices out and they are read back; the
 * renderer's own device never meets the solver's.
 *
 * A vertex is [VERTEX_BYTES] bytes, as ditto3D-renderer's `MeshData` lays it out: the position as three floats, at
 * 12 the normal folded onto an octahedron as two signed 16-bit numbers, at 20 the colour as four bytes, and at 24 the
 * texture coordinates as two floats. Positions and normals are the 16 bytes that change, and only they cross from
 * the GPU when the cloth is shown again.
 *
 * Showing costs one pass of O(D + F) for D drawn vertices and F triangles, and a readback of 16 D bytes.
 */
public class GpuView(private val gpu: Gpu, solver: GpuSolver, skin: Skin) : AutoCloseable {
    /** How many vertices are drawn. */
    public val vertexCount: Int = skin.vertexOf.size

    /** The drawn vertices, [VERTEX_BYTES] each. */
    public val vertices: SharedMemory = SharedMemory(VERTEX_BYTES * vertexCount)
    private val view = gpu.buffer("view", 4L * VIEW)
    private val fans: GpuBuffer
    private val skinBuffer = gpu.buffer("skin", 4L * vertexCount)
    private val shown = gpu.buffer("shown", 4L * MOVING * vertexCount)
    private val pass: Pass

    init {
        val topology = solver.model.topology
        require(skin.vertexOf.all { it in 0 until topology.vertexCount }) { "a drawn vertex stands for a vertex the cloth does not have" }
        // The triangles round each vertex of the cloth: rows, then their entries.
        val rows = IntArray(topology.vertexCount + 1)
        for (vertex in topology.faces) rows[vertex + 1]++
        for (v in 0 until topology.vertexCount) rows[v + 1] += rows[v]
        val next = rows.copyOf()
        val items = IntArray(topology.faces.size)
        for (corner in topology.faces.indices) items[next[topology.faces[corner]]++] = corner / 3
        fans = gpu.buffer("fans", 4L * (rows.size + maxOf(items.size, 1)))
        gpu.write(fans, rows + items)
        gpu.write(skinBuffer, skin.vertexOf)
        vertices.scatter(skin.colours, 1, VERTEX_BYTES, COLOUR_AT)
        vertices.scatter(IntArray(skin.uv.size) { skin.uv[it].toRawBits() }, 2, VERTEX_BYTES, UV_AT)
        pass = solver.make.pass(
            Shaders.ROOM + Shaders.CELLS + Shaders.SHOW, "show", vertexCount, "rrrrrrrw",
            solver.positions, solver.before, solver.velocity, view, solver.search.net, fans, skinBuffer, shown,
        )
    }

    /**
     * Brings [vertices] up to date with the steps the solver has been handed so far, and calls [done] once they are:
     * later, as [Gpu.read] calls back.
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
        require(back in 0.0..1.0 && ahead >= 0.0) { "the cloth can not be shown $back of the way back and $ahead s ahead" }
        gpu.write(view, floatArrayOf(back.toFloat(), ahead.toFloat()))
        val encoder = gpu.encoder()
        pass.run(encoder)
        encoder.submit()
        gpu.readInts(shown, MOVING * vertexCount) {
            vertices.scatter(it, MOVING, VERTEX_BYTES)
            done()
        }
    }

    override fun close() {
        listOf(view, fans, skinBuffer, shown).forEach { it.close() }
        vertices.close()
    }

    public companion object {
        /** The size of a drawn vertex, and where its colour and its texture coordinates are in it, in bytes. */
        public const val VERTEX_BYTES: Int = 48
        public const val COLOUR_AT: Int = 20
        public const val UV_AT: Int = 24

        /** The numbers of a vertex that change as the cloth moves: three of its position and one of its normal. */
        private const val MOVING = 4

        /** The numbers that say what is shown: the share of the way back, and the seconds ahead. */
        private const val VIEW = 2
    }
}
