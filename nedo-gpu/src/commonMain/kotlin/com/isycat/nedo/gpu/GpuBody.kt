package com.isycat.nedo.gpu

import com.isycat.nedo.sim.Collider
import com.isycat.nedo.sim.Topology
import kotlin.math.log2
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * The body as the cloth meets it, on the GPU: for each cloth vertex the nearest point of each part of [collider], which
 * [GpuElastic] pushes the vertex away from, and what the friction that holds it there has given. The same as
 * [Collider.planes], in 32-bit floats.
 *
 * When the body has moved, its triangles are sorted into a grid anew, which costs O(F). Finding the planes costs
 * O(V k) for V cloth vertices with k body triangles in reach of each.
 *
 * @param positions where the cloth is, and after it the body: what the push is worked out at.
 * @param origin where both were when the step began, which friction measures sliding from.
 * @param before where both were when the last step began, which friction is measured from when rest is judged.
 * @param heading where the cloth goes in the step by its velocity alone. When the body is looked for once a step, it is
 * looked for along that way.
 * @param control the numbers the GPU keeps to decide what to do next: a step that met a list with no room keeps
 * nothing. See cells.wgsl.
 * @param look how far from the cloth the body is looked for, and when.
 */
internal class GpuBody(
    private val make: Passes,
    private val collider: Collider,
    private val clothVertices: Int,
    positions: GpuBuffer,
    origin: GpuBuffer,
    before: GpuBuffer,
    heading: GpuBuffer,
    control: GpuBuffer,
    private val look: Look,
) : AutoCloseable {
    private val gpu = make.gpu
    private val topology = collider.topology
    private val meanEdge = edgeLengths().average()

    /** Where the body is going during the step, one position per body vertex. */
    val pose: GpuBuffer = gpu.buffer("body pose", Points.BYTES * topology.vertexCount)

    /** How many parts the body has. */
    val parts: Int get() = collider.parts

    /** What every contact had given when the step began: three numbers per cloth vertex and part. */
    val held: GpuBuffer = gpu.buffer("held by the body", 12L * clothVertices * collider.parts)

    /** What every contact had given when the last step began. */
    val heldBefore: GpuBuffer = gpu.buffer("held by the body a step ago", held.bytes)

    /** Two numbers of four per cloth vertex and part, and then four more that later looks go by. See body_planes.wgsl. */
    val planes: GpuBuffer = gpu.buffer("body planes", 4L * 3 * PLANE * clothVertices * collider.parts)

    /**
     * The distance within which the body is looked for and the width of the grid's cells, m, the number of the pose, and how
     * far it is from the last one at most, m. Then which vertices of the cloth are led, a bit each: see [lead].
     */
    private val frame = gpu.buffer("body grid frame", 16L + 4L * groups(clothVertices, LED_BITS))

    /** Counts the poses, so that what was found for one is not taken for another. */
    private var poses = 0
    private val cellsLog = (log2(CELLS_PER_FACE.toDouble() * topology.faceCount) / 3).roundToInt().coerceIn(MIN_CELLS_LOG, MAX_CELLS_LOG)
    private val cells = 1 shl 3 * cellsLog
    private val tally = gpu.buffer("body cell counts", 4L * cells)
    private val starts = gpu.buffer("body cell starts", Scan.startsBytes(cells))
    private val sums = gpu.buffer("body run sums", Scan.sumsBytes(cells))
    private val lists = Lists(topology, collider.partOf)
    private val items = gpu.buffer("body cell items", 4L * (BALL * topology.faceCount + itemRoom()))
    private val mesh = gpu.buffer("body mesh", 4L * lists.numbers.size)
    private val sort: List<Pass>
    private val find: Pass
    private val findAtRest: Pass

    /** As [find], but for the vertices that are led, or null while none is. */
    private var findSolved: Pass? = null
    private val withLed: Lazy<Pass>
    private val hold: Pass

    /** Whether the body has moved since its triangles were last sorted. */
    private var unsorted = true

    /** How far each vertex goes along each axis in the step recorded last, m. */
    private val way = DoubleArray(collider.next.size)

    /** Where the body was last told to go. */
    private var sent = collider.next

    init {
        gpu.write(mesh, lists.numbers)
        gpu.write(held, FloatArray(3 * clothVertices * collider.parts))
        gpu.write(heldBefore, FloatArray(3 * clothVertices * collider.parts))
        gpu.write(tally, IntArray(cells))
        gpu.write(planes, FloatArray(3 * PLANE * clothVertices * collider.parts))
        send()
        val names = partsNamed(collider.parts) + given("BODY_CELLS_LOG", cellsLog) + given("BODY_FACE_COUNT", topology.faceCount) +
            given("BODY_BALLS", BALL * topology.faceCount) + lists.names
        val sorting = names + Shaders.BODY_GRID + Shaders.BODY_SORT
        val scanning =
            given("BODY_CELLS", cells) +
                "fn scan_size() -> u32 {\n    return BODY_CELLS;\n}\nfn beside() -> vec3<u32> {\n    return vec3<u32>();\n}\n" +
                Shaders.SCAN
        fun sort(entry: String) = make.pass(sorting, entry, topology.faceCount, "rrrwrw", pose, mesh, frame, tally, starts, items)
        fun scan(entry: String, count: Int) = make.pass(scanning, entry, count, "rww", tally, starts, sums)
        // The second sort takes the counts back to zero.
        sort = listOf(
            sort("body_count"),
            scan("scan_blocks", WORKGROUP * groups(cells, Scan.BLOCK)),
            scan("scan_starts", WORKGROUP * groups(cells, Scan.BLOCK)),
            sort("body_fill"),
        )
        // By powers of four, so that there are few programs to make ahead of time. Only the look along the way needs the room.
        val partRoom = generateSequence(1) { 4 * it }.first { it >= collider.parts }
        fun finding(going: Boolean, passesLed: Boolean) =
            "const GOING: bool = $going;\nconst PASSES_LED: bool = $passesLed;\nconst PART_ROOM: u32 = ${if (going) partRoom else 1}u;\n" +
                names + Shaders.BODY_GRID + Shaders.CLOSEST + Shaders.BODY_PLANES
        fun find(at: GpuBuffer, from: GpuBuffer, passesLed: Boolean = false) = make.pass(
            finding(going = at === heading, passesLed), "body_planes", clothVertices, "rrrrrrrw",
            at, from, pose, mesh, frame, starts, items, planes,
        )
        find = find(if (look.once) heading else positions, origin)
        findAtRest = find(positions, before)
        withLed = lazy { find(positions, origin, passesLed = true) }
        hold = make.pass(
            names + Shaders.FRICTION + Shaders.BODY, "body_hold", clothVertices, "rrrwr",
            positions, origin, planes, held, control,
        )
    }

    private fun edgeLengths() = DoubleArray(topology.edgeCount) { e ->
        var square = 0.0
        for (axis in 0 until 3) {
            val along = collider.next[3 * topology.edges[2 * e] + axis] - collider.next[3 * topology.edges[2 * e + 1] + axis]
            square += along * along
        }
        sqrt(square)
    }

    /**
     * How many entries the grid's lists can come to. A triangle's box is as wide as its longest side and twice the
     * reach at most, and a cell [WIDTH] times as wide as the mean side and twice the reach, so however far that is, a box spans no
     * more cells than its side is mean sides by [WIDTH], and two. The sides may grow by [STRETCH] as the body moves.
     */
    private fun itemRoom(): Int {
        val lengths = edgeLengths()
        val longest = DoubleArray(topology.faceCount)
        for (h in topology.faces.indices) {
            longest[h / 3] = max(longest[h / 3], lengths[lists.faceEdges[h]])
        }
        return longest.sumOf { side ->
            val across = (max(1.0, STRETCH * side / meanEdge) / WIDTH).toInt() + 2
            minOf(across * across * across, cells)
        }
    }

    /** How long the steps are that are recorded from now on, s. */
    var dt = 0.0

    /** How far the body goes at most in the step recorded next, m. */
    var stride = 0.0
        private set

    private var jolt = 0.0

    /**
     * How much further or in which other way any vertex of the body goes in the step being recorded than in the one before, m. Asked
     * again before the body is told to move, there is none.
     */
    fun jolt(): Double = jolt.also { jolt = 0.0 }

    /** Sends the body's pose to the GPU. Call it after the body is told to move. */
    fun send() {
        gpu.write(pose, Points.pack(collider.next))
        // A body that the solve carries starts from where that has it, which is where it was told to go unless cloth held it back.
        val from = if (look.once) collider.current else sent
        val change = DoubleArray(way.size) {
            val goes = collider.next[it] - from[it]
            (goes - way[it]).also { _ -> way[it] = goes }
        }
        sent = collider.next.copyOf()
        moved(furthest(way), furthest(change))
    }

    /** Says that [pose] is another now, no vertex of it further than [stride] from where the step begins, m, and how much of a [jolt] that is. */
    fun moved(stride: Double, jolt: Double) {
        this.stride = stride
        this.jolt = jolt
        val within = when {
            // The cloth may stay where it is while the body goes its whole way.
            look.once -> look.reach + stride
            stride > RUSH * dt -> max(look.reach, OVER * stride)
            else -> look.reach
        }
        poses = poses % MOST_POSES + 1
        gpu.write(frame, floatArrayOf(within.toFloat(), (WIDTH * (2 * within + meanEdge)).toFloat(), poses.toFloat(), stride.toFloat()))
        unsorted = true
    }

    /** Sets what every contact with the body had given when the step began, three numbers per vertex and part. */
    fun setHeld(values: DoubleArray): Unit = gpu.write(held, FloatArray(values.size) { values[it].toFloat() })

    /** Records what a step begins with: the planes, when they are found once a step. */
    fun begin(encoder: GpuEncoder) {
        sortIfMoved(encoder)
        if (look.once) find.run(encoder)
    }

    /**
     * Records the planes being found that the gradient needs, unless they are found once a step, or [atRest] as rest is
     * judged by them: with friction measured over the whole of the last step. With [solvedOnly] those of vertices that are led
     * stay as they are.
     */
    fun look(encoder: GpuEncoder, atRest: Boolean = false, solvedOnly: Boolean = false) {
        sortIfMoved(encoder)
        if (atRest) {
            findAtRest.run(encoder)
        } else if (!look.once) {
            (findSolved?.takeIf { solvedOnly } ?: find).run(encoder)
        }
    }

    /** Sets which vertices of the cloth are [led], or that none is. */
    fun lead(led: BooleanArray?) {
        if (look.once) return
        findSolved = if (led == null) null else withLed.value
        val bits = FloatArray(groups(clothVertices, LED_BITS)) { at ->
            (0 until LED_BITS).sumOf { if (led?.getOrNull(LED_BITS * at + it) == true) 1 shl it else 0 }.toFloat()
        }
        gpu.write(frame, bits, offset = 16L)
    }

    /** Records what every contact has given being carried over to the next step. */
    fun keep(encoder: GpuEncoder) {
        encoder.copy(held, heldBefore, held.bytes)
        if (!look.once) find.run(encoder)
        hold.run(encoder)
    }

    private fun sortIfMoved(encoder: GpuEncoder) {
        if (unsorted) sort.forEach { it.run(encoder) }
        unsorted = false
    }

    override fun close(): Unit = listOf(pose, held, heldBefore, planes, frame, tally, starts, sums, items, mesh).forEach { it.close() }

    /**
     * @property reach the distance within which a cloth vertex looks for a body that stands still, m.
     * @property once whether the planes are found once a step, where the cloth is when it begins, and not for every
     * proposal: see [com.isycat.nedo.sim.SolverSettings.bodyAsPlanes].
     */
    internal class Look(val reach: Double, val once: Boolean)

    /** The lists that stay as they are while the body moves, one after another, and the names of where each starts. */
    private class Lists(topology: Topology, partOf: IntArray) {
        val numbers: IntArray
        val names: String

        /** The edge from each corner of each triangle to the triangle's next. */
        val faceEdges: IntArray

        init {
            faceEdges = edgesOf(topology)
            val around = rows(topology.vertexCount, topology.faces) { it }
            val beside = rows(topology.edgeCount, faceEdges) { it / 3 }
            val lists = listOf(
                "BODY_FACES" to topology.faces,
                "BODY_FACE_EDGES" to faceEdges,
                "BODY_PARTS" to partOf,
                "BODY_AROUND_ROWS" to around.first,
                "BODY_AROUND" to around.second,
                "BODY_BESIDE_ROWS" to beside.first,
                "BODY_BESIDE" to beside.second,
            )
            var at = 0
            names = lists.joinToString("") { (name, list) -> given(name, at).also { at += list.size } }
            numbers = IntArray(at)
            at = 0
            for ((_, list) in lists) {
                list.copyInto(numbers, at)
                at += list.size
            }
        }

        /** For each of [count] rows, [item] of every half-edge whose row [rowOf] names: where each starts, and all. */
        private fun rows(count: Int, rowOf: IntArray, item: (Int) -> Int): Pair<IntArray, IntArray> {
            val start = IntArray(count + 1)
            for (row in rowOf) start[row + 1]++
            for (row in 0 until count) start[row + 1] += start[row]
            val next = start.copyOf()
            val items = IntArray(rowOf.size)
            for (half in rowOf.indices) items[next[rowOf[half]]++] = item(half)
            return start to items
        }

        companion object {
            /**
             * The edge of every half-edge of the triangles, looked up among those that share its lower end: O(F + E), and nothing is
             * allocated for each, as it is made anew for every simulation.
             */
            private fun edgesOf(topology: Topology): IntArray {
                val edges = topology.edges
                val start = IntArray(topology.vertexCount + 1)
                for (e in 0 until topology.edgeCount) start[minOf(edges[2 * e], edges[2 * e + 1]) + 1]++
                for (v in 0 until topology.vertexCount) start[v + 1] += start[v]
                val next = start.copyOf()
                val sharing = IntArray(topology.edgeCount)
                for (e in 0 until topology.edgeCount) sharing[next[minOf(edges[2 * e], edges[2 * e + 1])]++] = e
                return IntArray(topology.faces.size) { half ->
                    val a = topology.faces[half]
                    val b = topology.faces[half - half % 3 + (half % 3 + 1) % 3]
                    var at = start[minOf(a, b)]
                    while (maxOf(edges[2 * sharing[at]], edges[2 * sharing[at] + 1]) != maxOf(a, b)) at++
                    sharing[at]
                }
            }
        }
    }

    private companion object {
        /** Numbers for the plane of a vertex and a part, and for the ball around a triangle. */
        const val PLANE = 8

        /** Vertices to a number that says which are led. */
        const val LED_BITS = 16

        /**
         * How far a body that the solve carries is looked for where it goes over [RUSH], as a share of how far it goes in the step. Cloth
         * that it goes over must be found however deep that lies in the pose, or only the body's own vertices push it on, and they wait.
         */
        const val OVER = 1.5

        /**
         * How wide a cell of the body's grid is, as a share of how wide the box of a triangle of middling size is. Narrower ones list
         * fewer triangles each and take longer to fill.
         */
        const val WIDTH = 0.65

        /** Every whole number up to this is itself as a 32-bit float. */
        const val MOST_POSES = 1 shl 24
        const val BALL = 4
        const val CELLS_PER_FACE = 4
        const val MIN_CELLS_LOG = 3
        const val MAX_CELLS_LOG = 6

        /** How many times its first length a side of the body's triangles may come to. */
        const val STRETCH = 1.5
    }
}
