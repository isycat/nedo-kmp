package com.isycat.nedo.gpu

import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.sim.CollisionMesh
import com.isycat.nedo.sim.ContactFilter
import com.isycat.nedo.sim.IntRows
import com.isycat.nedo.sim.SolverSettings
import kotlin.math.PI
import kotlin.math.sqrt

/**
 * The search for possible contacts, on the GPU: which vertices lie within the search distance of which triangles,
 * and which edges of which later edges. The same pairs as [com.isycat.nedo.sim.ContactDetector] lists, in no
 * order but by distance.
 *
 * Triangles and edges are sorted into two grids by counting, adding the counts up and writing. Then every vertex and
 * every edge looks through the cells around it for boxes near its own, and what it finds is measured in a pass of its
 * own. The lists are sorted by how far apart the pairs are, so that whoever works on them can stop early (bands.wgsl). Nothing here is decided on the processor: every pass runs in as many workgroups as the GPU set when a vertex
 * asked for a search, and in none otherwise. A search costs O(N + C + P k), for N primitives, C cells, P pairs and k
 * the candidates the grid offers per pair.
 *
 * Where only a few vertices have used up their room, only their pairs are searched for again, by having all primitives look for
 * theirs: see few.wgsl.
 *
 * When a list has no room for what was found, the search has failed: nothing moves and no time passes until
 * [grow] has made room. [report] says which list it was.
 *
 * @param x where the whole mesh starts, which the grid and the room for pairs are sized by.
 * @param positions where the mesh is: the cloth's vertices, then the body's.
 * @param heading the first guess of where the cloth's vertices go in the step, while a search is to look ahead.
 * @param reference where the mesh is searched, which is noted here: the reach of the following moves is measured from
 * it. It lies ahead of [positions], on the way the cloth is heading. See foresee.wgsl. Behind it lies how much room each vertex
 * has: see room.wgsl.
 * @param pace what tells how much room a vertex needs: where its velocity takes it, where the step began, and what is known of all
 * vertices together, which carried.wgsl describes.
 */
internal class GpuSearch(
    private val make: Passes,
    model: ClothModel,
    val mesh: CollisionMesh,
    settings: SolverSettings,
    x: DoubleArray,
    private val positions: GpuBuffer,
    private val heading: GpuBuffer,
    private val reference: GpuBuffer,
    private val pace: List<GpuBuffer>,
) : AutoCloseable {
    private val gpu = make.gpu
    private val scene = make.scene
    private val primitives = maxOf(mesh.faceCount + mesh.edgeCount, 1)
    val query = settings.queryRadius
    private val cloth = Extent(x, mesh, 0, mesh.clothFaceCount, 0, mesh.clothEdgeCount, mesh.clothVertexCount)
    private val body = Extent(
        x,
        mesh,
        mesh.clothFaceCount,
        mesh.faceCount,
        mesh.clothEdgeCount,
        mesh.edgeCount,
        mesh.vertexCount - mesh.clothVertexCount,
    )

    private val faceExtents = extents(x, mesh.faces, 3)
    private val edgeExtents = extents(x, mesh.edges, 2)

    /** As the NeDO reference has it: 64 cells a side, or 32 for a small mesh. */
    private val cellsLog = if (maxOf(mesh.faceCount, mesh.edgeCount) >= LARGE_MESH) 6 else 5

    /** The cells of both grids: the triangles', then the edges'. See cells.wgsl. */
    private val cells = 2 * (if (mesh.faceCount > mesh.clothFaceCount) 2 else 1) * ((1 shl 3 * cellsLog) + LARGE_CELLS)

    /** The most pairs a list can hold, with one buffer for the pairs of both lists that matter at a time. */
    private val mostPairs = minOf(gpu.largestBuffer / (2 * PAIR), MOST_PAIRS).toInt()

    /**
     * How many pairs each list has room for. To begin with, the pairs of [LAYERS] layers of the cloth lying on each
     * other everywhere, on the body.
     */
    var pairRoom = within(query).let { minOf(maxOf(it.first, it.second).toInt() + MIN_PAIRS, mostPairs) }
        private set

    /** How many pairs with boxes near each other each of the two lists of those has room for. */
    var candidateRoom = minOf(CANDIDATES_PER_PAIR * pairRoom.toLong(), mostPairs.toLong()).toInt()
        private set

    /**
     * About how many pairs of a vertex and a triangle, and how many pairs of edges, lie within [distance] of each
     * other when [LAYERS] layers of the cloth lie on each other everywhere, on the body.
     */
    private fun within(distance: Double): Pair<Double, Double> {
        val onBody = minOf(cloth.area, body.area)
        val vertexPairs = minOf(LAYERS * cloth.verticesNear(cloth, cloth.area, distance), cloth.vertices.toDouble() * cloth.faces) +
            cloth.verticesNear(body, onBody, distance) + body.verticesNear(cloth, onBody, distance)
        val edgePairs = minOf(LAYERS * cloth.edgesNear(cloth, cloth.area, distance), cloth.edges.toDouble() * cloth.edges) / 2 +
            cloth.edgesNear(body, onBody, distance)
        return Pair(vertexPairs, edgePairs)
    }

    /**
     * Room for the pairs that touch, with their closest points within [radius] of each other, in a table that is to
     * stay half empty: a power of two.
     */
    fun touchRoom(radius: Double): Int {
        val touching = within(radius).let { minOf(it.first, pairRoom.toDouble()) + minOf(it.second, pairRoom.toDouble()) }
        return (2 * (touching.toInt() + MIN_PAIRS)).takeHighestOneBit() shl 1
    }

    /** Numbers the GPU keeps to decide what to do next. See cells.wgsl. */
    val control: GpuBuffer = gpu.buffer("control", 4L * CONTROL)

    /** How many workgroups take turns at the pairs that are sifted: no more than there is ever work for. */
    val striders: Int get() = minOf(2 * groups(pairRoom), STRIDERS)

    /** Workgroup counts, three numbers for each kind of pass the GPU decides about. See decide.wgsl. */
    private val counts = gpu.buffer("workgroup counts", 12L * KINDS)
    val allowed: Allowed = Allowed(counts, ::most)

    /**
     * How many pairs, and pairs with boxes near each other, a search may list: all there is room for, and where the GPU
     * does not size its own work about twice what there are, since the passes over them are then as long as this.
     */
    private var pairLimit = pairRoom
    private var candidateLimit = candidateRoom

    /** Two numbers per pair of a vertex and a triangle. See pairs.wgsl. */
    var vertexPairs: GpuBuffer = gpu.buffer("vertex pairs", 8L * pairRoom)
        private set

    /** Two numbers per pair of edges. */
    var edgePairs: GpuBuffer = gpu.buffer("edge pairs", 8L * pairRoom)
        private set

    /** Whether there is no list of pairs to go on with: none has been searched for yet, or the last search failed. */
    var stale = true
        private set

    /** What the last [report] read. */
    private var last = IntArray(CONTROL)

    /** The triangles, edges and filter of the whole mesh. See cells.wgsl. */
    val net: GpuBuffer

    /** What decide.wgsl says of the search at hand: see there. */
    private val gate = gpu.buffer("gate", 4L * NO_SEARCH.size)
    private val none = gpu.buffer("none", 4L * NO_SEARCH.size)
    private val once = Allowed(gate) { 1 }

    /** The boxes of all triangles and edges, a triangle of every vertex, and room for all three: see grid.wgsl and few.wgsl. */
    private val boxes = gpu.buffer("boxes", 4L * ((BOX + 1) * primitives + 2 * mesh.vertexCount))
    private val ends = gpu.buffer("sorted boxes along x", 4L * primitives)
    private val sides = gpu.buffer("sorted boxes along y and z", 8L * primitives)
    private val names = gpu.buffer("names of sorted primitives", 16L * primitives)

    /** Where every vertex is, in four numbers. See spots.wgsl. Passes over pairs may overwrite it. */
    val spots: GpuBuffer = gpu.buffer("spots", 16L * mesh.vertexCount)
    private val tally = gpu.buffer("cell counts", 4L * cells)
    private val cellStarts = gpu.buffer("cell starts", Scan.startsBytes(cells))

    /** The pairs whose boxes are near each other: those of a vertex and a triangle, and behind the room for them those of edges. */
    private var nearBoxes = gpu.buffer("pairs with boxes near each other", 2 * PAIR * candidateRoom)

    /** The pairs of both lists as they are found, before they are sorted, in the same way. */
    private var foundPairs = gpu.buffer("found pairs", 2 * PAIR * pairRoom)
    private val sums = gpu.buffer("cell block sums", Scan.sumsBytes(cells))

    /** The vertices or edges that look for others in one workgroup: each has a team of invocations, or 32. See seekers.wgsl. */
    private val seekers = GROUP / if (gpu.team > 0) gpu.team else LOOKING

    /** One of the triangles around each vertex, or a number below zero where it has none. */
    private val faceOf = IntArray(mesh.vertexCount) { -1 }.also { of -> for (i in mesh.faces.indices) of[mesh.faces[i]] = i / 3 }

    /**
     * How many vertices a search for only a few may be for. In a small mesh one for all costs little. A vertex without a triangle would not
     * be found by the few's triangles.
     */
    private val mostFew = if (faceOf.any { it < 0 }) 0 else minOf(MOST_FEW, mesh.vertexCount / FEWEST_SHARE)

    private val demand: Pass
    private val decide: Pass
    private val decidePatiently: Pass
    private val decideForFast: Pass
    private var passes: List<CountedPass>
    private val foresee: CountedPass
    private val stand: CountedPass

    init {
        val filter = ContactFilter.of(model.topology, settings.filterRings, model.stitches)
        val lists = listOf(
            mesh.faces, mesh.edges, filter.group, filter.near.start, filter.near.items,
            filter.faceMembers.start, filter.faceMembers.items, filter.edgeMembers.start, filter.edgeMembers.items,
            vertexMarks(filter, model.topology.faces), edgeMarks(filter, model.topology.edges),
        )
        val header = IntArray(lists.size)
        var at = lists.size
        for ((index, list) in lists.withIndex()) {
            header[index] = at
            at += list.size
        }
        net = gpu.buffer("net", 4L * at)
        gpu.write(net, lists.fold(header) { all, list -> all + list })
        gpu.write(control, IntArray(CONTROL))
        gpu.write(boxes, faceOf, offset = 4L * BOX * (mesh.faceCount + mesh.edgeCount))
        gpu.write(none, NO_SEARCH)
        gpu.write(gate, NO_SEARCH)
        scene[SceneValue.ALL_FACES] = mesh.faceCount
        scene[SceneValue.EDGES] = mesh.clothEdgeCount
        scene[SceneValue.ALL_EDGES] = mesh.edgeCount
        scene[SceneValue.SELF_CONTACT] = if (settings.selfContact) 1 else 0
        scene[SceneValue.CELLS_LOG] = cellsLog
        scene[SceneValue.CANDIDATE_ROOM] = candidateRoom
        scene[SceneValue.PAIR_ROOM] = pairRoom
        scene[SceneValue.STRIDERS] = striders
        scene[SceneValue.MOST_FEW] = mostFew
        val fineness = fineness(maxOf(faceExtents.last(), edgeExtents.last()) + 2 * query)
        scene[SceneValue.SPOTS] = fineness
        scene[SceneValue.SPOT] = 1 / fineness
        scene[SceneValue.QUERY] = settings.queryRadius
        val smallFace = small(extents(x, mesh.faces, 3, 0, mesh.clothFaceCount))
        val smallEdge = small(extents(x, mesh.edges, 2, 0, mesh.clothEdgeCount))
        val smallBodyFace = small(extents(x, mesh.faces, 3, mesh.clothFaceCount, mesh.faceCount))
        val smallBodyEdge = small(extents(x, mesh.edges, 2, mesh.clothEdgeCount, mesh.edgeCount))
        scene[SceneValue.FACE_SMALL] = smallFace
        scene[SceneValue.EDGE_SMALL] = smallEdge
        scene[SceneValue.BODY_FACE_SMALL] = smallBodyFace
        scene[SceneValue.BODY_EDGE_SMALL] = smallBodyEdge
        scene[SceneValue.FACE_CELL] = TIGHT * (query + smallFace / 2)
        scene[SceneValue.EDGE_CELL] = TIGHT * (query + smallEdge)
        scene[SceneValue.BODY_FACE_CELL] = TIGHT * (query + smallBodyFace / 2)
        scene[SceneValue.BODY_EDGE_CELL] = TIGHT * (query + smallBodyEdge)
        scene[SceneValue.LARGE_FACE_CELL] = TIGHT * (query + faceExtents.last() / 2)
        scene[SceneValue.LARGE_EDGE_CELL] = TIGHT * (query + edgeExtents.last())

        val deciding = "const SEEKERS: u32 = ${seekers}u;\n" + Shaders.ROOM + Shaders.CELLS + Shaders.BANDS + Shaders.ALLOW + Shaders.DECIDE
        demand = make.pass(deciding, "demand", 1, "www", control, counts, gate)
        decide = make.pass(deciding, "decide", 1, "www", control, counts, gate)
        decidePatiently = make.pass(deciding, "decide_patiently", 1, "www", control, counts, gate)
        decideForFast = make.pass(deciding, "decide_for_fast", 1, "www", control, counts, gate)
        val looking = Shaders.ROOM + Shaders.CELLS + Shaders.CARRIED + Shaders.FORESEE

        fun looking(entry: String) = make.counted(
            allowed, OVER_POINTS, looking, entry, "rrwrrrr",
            positions, heading, reference, pace[0], pace[1], pace[2], control,
        )
        foresee = looking("foresee")
        stand = looking("stand")
        passes = passes(make)
    }

    /** The most workgroups a pass of [kind] can have as things are, as decide.wgsl and found.wgsl allow them. */
    private fun most(kind: Int): Int = when (kind) {
        OVER_POINTS -> groups(mesh.vertexCount)
        OVER_PRIMITIVES -> groups(maxOf(mesh.faceCount + mesh.edgeCount, mesh.vertexCount))
        OVER_CELLS -> groups(cells, Scan.BLOCK)
        OVER_SEEKERS -> groups(mesh.vertexCount, seekers) + groups(groups(mesh.clothEdgeCount, BESIDE), seekers)
        OVER_STRIDES -> striders
        else -> 2 * groups(pairLimit, SORTERS)
    }

    /** The passes of one search, on the lists as they are now. */
    private fun passes(make: Passes): List<CountedPass> {
        fun pass(code: String, entry: String, kind: Int, uses: String, vararg buffers: GpuBuffer) =
            make.counted(allowed, kind, Shaders.ROOM + Shaders.CELLS + code, entry, uses, *buffers)
        val scan = Shaders.GRID_SCAN + Shaders.SCAN
        val teamwork = gpu.teamwork()
        val seek = teamwork + (if (gpu.team > 0) Shaders.SEEK_BY_TEAM else Shaders.SEEK) + Shaders.BOXES + Shaders.FEW + Shaders.SEEKERS
        val measuring = teamwork + Shaders.SPOTS + Shaders.BANDS + Shaders.CLOSEST + Shaders.MEASURE + Shaders.PAIRS
        val noting = Shaders.ROOM + Shaders.CELLS + Shaders.BANDS + Shaders.DRIFT + Shaders.ALLOW + Shaders.FOUND
        val gridding = Shaders.SPOTS + Shaders.BOXES + Shaders.FEW + Shaders.GRID
        return listOf(
            pass(gridding, "grid_count", OVER_PRIMITIVES, "rrwwww", reference, net, boxes, tally, control, spots),
            pass(scan, "scan_blocks", OVER_CELLS, "rww", tally, cellStarts, sums),
            pass(scan, "scan_starts", OVER_CELLS, "rwwr", tally, cellStarts, sums, control),
            pass(Shaders.GRID_FILL, "grid_fill", OVER_PRIMITIVES, "rrwrwww", net, boxes, tally, cellStarts, ends, names, sides),
            pass(seek, "seek", OVER_SEEKERS, "rrrrrwwr", reference, cellStarts, ends, sides, names, nearBoxes, control, boxes),
            pass(measuring, "measure", OVER_STRIDES, "rrrrww", spots, net, names, nearBoxes, foundPairs, control),
            make.counted(once, 0, noting, "found", "ww", control, counts),
            pass(Shaders.BANDS + Shaders.SORT, "sort", OVER_PAIRS, "rwww", foundPairs, vertexPairs, edgePairs, control),
        )
    }

    /** Whose asking is enough for a search: any vertex's, that of many or of one fast vertex, or only a fast one's. See decide.wgsl. */
    enum class Ask { ANY, MANY, FAST }

    /** Records a search being asked for whatever the cloth did, as at the start of a time step. */
    fun demand(encoder: GpuEncoder) {
        demand.run(encoder)
        stale = false
    }

    /**
     * Records the search that is made if enough vertices asked for one: see [Ask]. It looks [ahead] of the cloth while that is
     * on the way its velocity takes it, and otherwise where it is.
     */
    fun searchIfAsked(encoder: GpuEncoder, ask: Ask = Ask.ANY, ahead: Boolean = true) {
        when (ask) {
            Ask.ANY -> decide
            Ask.MANY -> decidePatiently
            Ask.FAST -> decideForFast
        }.run(encoder)
        ifSearched(encoder) {
            (if (ahead) foresee else stand).run(encoder)
            for (pass in passes) pass.run(encoder)
        }
    }

    /** Records the last [searchIfAsked] being over: a search recorded next is not made unless what decides about it runs. */
    fun forget(encoder: GpuEncoder): Unit = encoder.copy(none, gate, none.bytes)

    /** Records [work] that does nothing unless the last [searchIfAsked] made a search. */
    fun ifSearched(encoder: GpuEncoder, work: () -> Unit): Unit = encoder.onlyIf(gate, work = work)

    /**
     * Where the GPU does not size its own work, fits the length of the passes over the lists to what [report] last
     * read. When the lists become shorter, the next step starts with a search, so that none holds more than the passes over
     * it reach. Steps recorded before keep the length they have.
     *
     * When that happens depends on when the answer arrives, so a run that is to repeat exactly does without.
     */
    fun fit() {
        if (gpu.sizesItsOwnWork || make.exact || last[CONTROL_SEARCHES] == 0) return
        val pairs = fitted(pairLimit, maxOf(last[CONTROL_VERTEX_PAIRS], last[CONTROL_EDGE_PAIRS]), pairRoom)
        val candidates = fitted(candidateLimit, maxOf(last[CONTROL_VERTEX_CANDIDATES], last[CONTROL_EDGE_CANDIDATES]), candidateRoom)
        if (pairs == pairLimit && candidates == candidateLimit) return
        if (pairs < pairLimit || candidates < candidateLimit) stale = true
        limit(pairs, candidates)
        scene.write()
    }

    private fun limit(pairs: Int, candidates: Int) {
        pairLimit = pairs
        candidateLimit = candidates
        scene[SceneValue.PAIR_ROOM] = pairs
        scene[SceneValue.CANDIDATE_ROOM] = candidates
    }

    /**
     * Makes room for what the failed search that [report] last read of found, twice what it needed, so that lists
     * that keep filling are grown only now and then. The cloth may move again from the next step recorded, and
     * everything that works on the lists of pairs must be made anew.
     *
     * @return why there can be no such room, or null when there now is.
     */
    fun grow(): String? {
        val pairs = maxOf(last[CONTROL_VERTEX_PAIRS], last[CONTROL_EDGE_PAIRS])
        val candidates = maxOf(last[CONTROL_VERTEX_CANDIDATES], last[CONTROL_EDGE_CANDIDATES])
        if (maxOf(pairs, candidates) > mostPairs) {
            return "$pairs pairs of primitives are within $query m of each other, out of $candidates whose boxes are, " +
                "and this GPU's lists hold $mostPairs at most"
        }
        if (pairs > pairRoom) {
            pairRoom = minOf(2L * pairs, mostPairs.toLong()).toInt()
            listOf(vertexPairs, edgePairs, foundPairs).forEach { it.close() }
            vertexPairs = gpu.buffer("vertex pairs", 8L * pairRoom)
            edgePairs = gpu.buffer("edge pairs", 8L * pairRoom)
            foundPairs = gpu.buffer("found pairs", 2 * PAIR * pairRoom)
            scene[SceneValue.STRIDERS] = striders
        }
        if (candidates > candidateRoom) {
            candidateRoom = minOf(2L * candidates, mostPairs.toLong()).toInt()
            nearBoxes.close()
            nearBoxes = gpu.buffer("pairs with boxes near each other", 2 * PAIR * candidateRoom)
        }
        limit(pairRoom, candidateRoom)
        scene.write()
        passes = passes(make)
        gpu.write(control, intArrayOf(0), offset = 4L * CONTROL_FULL)
        stale = true
        return null
    }

    /** Whether any cloth was fast in the last step that [report] has read of. See finish.wgsl. */
    val wasFast: Boolean get() = last[CONTROL_FAST] > 0 && last[CONTROL_FAST] >= last[CONTROL_STEPS]

    /** How many steps before the end of the last one that [report] has read of cloth was last hit fast, or null if it never was. See shallow.wgsl. */
    val sinceHit: Int? get() = last[CONTROL_HIT].takeIf { it > 0 }?.let { last[CONTROL_STEPS] - it }

    /** Reads what the last search found, once the steps submitted so far have run. */
    fun report(done: (Searched) -> Unit) {
        gpu.readInts(control, CONTROL_READ) { numbers ->
            last = numbers
            val full = numbers[CONTROL_FULL]
            val failure = when {
                full and PAIRS_FULL != 0 ->
                    "${numbers[CONTROL_VERTEX_PAIRS]} pairs of a vertex and a triangle and ${numbers[CONTROL_EDGE_PAIRS]} pairs " +
                        "of edges are within $query m of each other, and the lists have room for $pairLimit each"
                full != 0 ->
                    "the boxes of ${numbers[CONTROL_VERTEX_CANDIDATES]} vertices and triangles and of " +
                        "${numbers[CONTROL_EDGE_CANDIDATES]} pairs of edges are near each other, and the lists of those have " +
                        "room for $candidateLimit each"
                else -> null
            }
            done(
                Searched(
                    numbers[CONTROL_SEARCHES],
                    numbers[CONTROL_VERTEX_PAIRS],
                    numbers[CONTROL_EDGE_PAIRS],
                    failure,
                    numbers[CONTROL_STEPS],
                    letGo = numbers[CONTROL_LET_GO],
                ),
            )
        }
    }

    override fun close() {
        val buffers = listOf(control, counts, gate, none, vertexPairs, edgePairs, net, boxes, ends, sides, tally, cellStarts, sums) +
            listOf(nearBoxes, foundPairs, names, spots)
        buffers.forEach { it.close() }
    }

    /**
     * How much there is of a part of the mesh where it starts, and over how much area: what the room for pairs is
     * worked out from.
     */
    private class Extent(
        x: DoubleArray,
        mesh: CollisionMesh,
        firstFace: Int,
        endFace: Int,
        firstEdge: Int,
        endEdge: Int,
        val vertices: Int,
    ) {
        val faces = endFace - firstFace
        val edges = endEdge - firstEdge
        val area = (firstFace until endFace).sumOf { f ->
            val a = 3 * mesh.faces[3 * f]
            val b = 3 * mesh.faces[3 * f + 1]
            val c = 3 * mesh.faces[3 * f + 2]
            val ux = x[b] - x[a]
            val uy = x[b + 1] - x[a + 1]
            val uz = x[b + 2] - x[a + 2]
            val vx = x[c] - x[a]
            val vy = x[c + 1] - x[a + 1]
            val vz = x[c + 2] - x[a + 2]
            val nx = uy * vz - uz * vy
            val ny = uz * vx - ux * vz
            val nz = ux * vy - uy * vx
            sqrt(nx * nx + ny * ny + nz * nz) / 2
        }
        val edgeSum = (firstEdge until endEdge).sumOf { e ->
            val a = 3 * mesh.edges[2 * e]
            val b = 3 * mesh.edges[2 * e + 1]
            sqrt((0 until 3).sumOf { (x[a + it] - x[b + it]) * (x[a + it] - x[b + it]) })
        }
        private val edgeLength = if (edges == 0) 0.0 else edgeSum / edges

        /**
         * How many pairs of a vertex of this part and a triangle of [other] are within [q] of each other where the
         * two lie on each other over the area [covered]: each triangle there finds the vertices that lie on it, within
         * q of its three sides, or within q of a corner.
         */
        fun verticesNear(other: Extent, covered: Double, q: Double): Double {
            if (area == 0.0 || other.area == 0.0) return 0.0
            val reached = other.area / other.faces + 3 * other.edgeLength * q + PI * q * q
            return minOf(covered * other.faces / other.area * vertices / area * reached, vertices.toDouble() * other.faces)
        }

        /**
         * How many pairs of an edge of this part and an edge of [other] are within [q] of each other where the two lie
         * on each other over the area [covered]. An edge of this part reaches a strip of 2 q by its length with round
         * ends, and an edge of the other part that lies any way round touches that strip from as far as the strip's
         * outline times its own length over pi.
         */
        fun edgesNear(other: Extent, covered: Double, q: Double): Double {
            if (area == 0.0 || other.area == 0.0) return 0.0
            val strip = 2 * q * edgeLength + PI * q * q
            val outline = 2 * edgeLength + 2 * PI * q
            return minOf(
                covered * edges / area * other.edges / other.area * (strip + outline * other.edgeLength / PI),
                edges.toDouble() * other.edges,
            )
        }
    }

    companion object {
        /** Numbers in the control buffer, how many of them [report] reads, and where some are. See cells.wgsl. */
        const val CONTROL = 120
        const val CONTROL_READ = 114
        const val CONTROL_FULL = 1
        const val CONTROL_VERTEX_PAIRS = 2
        const val CONTROL_EDGE_PAIRS = 3
        const val CONTROL_SEARCHES = 4
        const val CONTROL_VERTEX_CANDIDATES = 5
        const val CONTROL_STEPS = 6
        const val CONTROL_EDGE_CANDIDATES = 7
        const val CONTROL_FAST = 15
        const val CONTROL_HIT = 112
        const val CONTROL_LET_GO = 113

        /** The bit of the number that says a search failed which says that the lists of pairs had no room. See found.wgsl. */
        const val PAIRS_FULL = 2

        /** The kinds of pass the GPU decides about. See decide.wgsl. */
        const val KINDS = 6
        const val OVER_POINTS = 0
        const val OVER_PRIMITIVES = 1
        const val OVER_CELLS = 2
        const val OVER_SEEKERS = 3
        const val OVER_PAIRS = 4
        const val OVER_STRIDES = 5

        /** The numbers of decide.wgsl's gate when there is no search. */
        private val NO_SEARCH = intArrayOf(0, 1, 1)

        /** How many of the searches were for only a few, in the control buffer. */
        const val CONTROL_FEW_SEARCHES = 115

        /** Numbers for the box of a triangle or an edge. See grid.wgsl. */
        private const val BOX = 5

        /** The most vertices that a search for only a few is for, in a large mesh, and how many times as many a small one has at least. */
        private const val MOST_FEW = 1024
        private const val FEWEST_SHARE = 32

        /** The most workgroups that take turns at the pairs: about what a large GPU works on at once. */
        private const val STRIDERS = 1024

        /**
         * How many steps a metre is packed positions are counted in (spots.wgsl): as fine as positions are known, or
         * less where the ways between the vertices of a pair, up to [longest] metres at the start, would not fit.
         */
        private fun fineness(longest: Double): Double {
            val steps = (MOST_FINE downTo 0).firstOrNull { ROOM_TO_STRETCH * longest * (1L shl it) < Int.MAX_VALUE }
            return (1L shl requireNotNull(steps) { "a triangle or an edge is $longest m long" }).toDouble()
        }

        private const val MOST_FINE = 32
        private const val ROOM_TO_STRETCH = 3

        /** Invocations in a workgroup, those that look for one seeker where a GPU has no teams, and those that sort pairs. */
        private const val GROUP = 64
        private const val LOOKING = 32

        /** How many edges look together. See seekers.wgsl. */
        private const val BESIDE = 4
        private const val SORTERS = 256

        /** The bit of a pair's second number that says the pair pushes apart. */
        const val PUSHES = 1 shl 31

        /** Bytes a pair takes, and the most pairs a list is ever given room for: 512 MB of them. */
        private const val PAIR = 8L
        private const val MOST_PAIRS = 1L shl 26

        /** The cells of a size of their own that large triangles or edges lie in. See cells.wgsl. */
        private const val LARGE_CELLS = 4096

        /** From this many triangles or edges on, the grids have 64 cells a side. As in the NeDO reference. */
        private const val LARGE_MESH = 8192

        /**
         * How wide a cell is for how far a search looks. The reference has two thirds. Narrower cells leave less to compare
         * and more runs of cells to find: four fifths is about the least of both where runs of all groups are found together.
         */
        private const val TIGHT = 0.8

        /** The share of primitives that count as small, and how much larger they may become. As in the NeDO reference. */
        private const val SMALL_SHARE = 0.95
        private const val SMALL_ROOM = 1.15

        /** Room for this many pairs with boxes near each other for every pair within the search distance. */
        private const val CANDIDATES_PER_PAIR = 2

        /** For the primitives of [corners] vertices from [first] until [end], the longest side of their boxes, m, in ascending order. */
        private fun extents(
            x: DoubleArray,
            vertices: IntArray,
            corners: Int,
            first: Int = 0,
            end: Int = vertices.size / corners,
        ): DoubleArray {
            val all = DoubleArray(end - first) { p ->
                var most = 0.0
                for (axis in 0 until 3) {
                    var low = Double.POSITIVE_INFINITY
                    var high = Double.NEGATIVE_INFINITY
                    for (corner in corners * (first + p) until corners * (first + p + 1)) {
                        val at = x[3 * vertices[corner] + axis]
                        low = minOf(low, at)
                        high = maxOf(high, at)
                    }
                    most = maxOf(most, high - low)
                }
                most
            }
            all.sort()
            return if (all.isEmpty()) doubleArrayOf(0.0) else all
        }

        /** The extent up to which a primitive counts as small. */
        private fun small(extents: DoubleArray): Double = SMALL_ROOM * extents[(SMALL_SHARE * (extents.size - 1)).toInt()]

        /**
         * For each cloth vertex, 64 marks of the corners of the triangles that [filter] keeps apart from it: a triangle none
         * of whose corners is marked is not one of them. One may be marked for nothing, since corners share marks.
         */
        private fun vertexMarks(filter: ContactFilter, faces: IntArray): IntArray {
            val marks = marks(filter, faces, 3, filter.faceMembers) { mixed(it) ushr 26 }
            return IntArray(2 * filter.group.size) { i ->
                val all = filter.near.fold(filter.group[i / 2], marks)
                (if (i % 2 == 0) all else all ushr 32).toInt()
            }
        }

        /** For each cloth edge, 32 marks of the ends of the edges that [filter] keeps apart from it, in the same way. */
        private fun edgeMarks(filter: ContactFilter, edges: IntArray): IntArray {
            val marks = marks(filter, edges, 2, filter.edgeMembers) { mixed(it) ushr 27 }
            return IntArray(edges.size / 2) { e ->
                (filter.edgeMembers.start[e] until filter.edgeMembers.start[e + 1])
                    .fold(0L) { all, i -> all or filter.near.fold(filter.edgeMembers.items[i], marks) }.toInt()
            }
        }

        private fun IntRows.fold(row: Int, marks: LongArray): Long =
            (start[row] until start[row + 1]).fold(0L) { all, i -> all or marks[items[i]] }

        /**
         * For each group of vertices, marks of at least one corner of every primitive of [corners] vertices that stands for
         * the group, as [members] says: the corner that is in the group, or the first where the group is stitched onto a side.
         */
        private fun marks(filter: ContactFilter, vertices: IntArray, corners: Int, members: IntRows, bit: (Int) -> Int): LongArray {
            val marks = LongArray(filter.group.size)
            for (p in 0 until vertices.size / corners) {
                for (i in members.start[p] until members.start[p + 1]) {
                    val group = members.items[i]
                    val inside = (0 until corners).map { vertices[corners * p + it] }.filter { filter.group[it] == group }
                    for (v in inside.ifEmpty { listOf(vertices[corners * p]) }) marks[group] = marks[group] or (1L shl bit(v))
                }
            }
            return marks
        }

        /** As `mixed` in cells.wgsl. */
        private fun mixed(v: Int): Int = v * -1640531527

        /** How many layers of cloth, lying on each other everywhere, the lists of pairs have room for. */
        private const val LAYERS = 3

        /**
         * The limit for a list of [used] entries that has [room], from [limit] as it was: twice what it holds, and kept
         * while it holds between a quarter and three quarters of it.
         */
        private fun fitted(limit: Int, used: Int, room: Int): Int {
            val fits = 4L * used >= limit || limit <= MIN_PAIRS
            return if (fits && 4L * used <= 3L * limit) limit else minOf(maxOf(2L * used, MIN_PAIRS.toLong()), room.toLong()).toInt()
        }

        /** Room for the pairs of a mesh so small that the estimate by area means nothing. */
        private const val MIN_PAIRS = 4096
    }
}

/**
 * What the last search for contacts on the GPU found.
 *
 * @param searches how many searches there have been.
 * @param vertexPairs how many vertices and triangles lie within the search distance of each other.
 * @param edgePairs how many pairs of edges do.
 * @param failure why the search failed, if it did. Nothing has moved and no time has passed since, and nothing will
 * until room is made for what it found, as [GpuSimulation] does.
 * @param steps how many time steps have been taken. One that met a failed search is not one of them.
 * @param forgotten how many touching pairs had no room to remember what they had given to friction when the last
 * step ended. Friction lets those creep, as it does every pair when it does not hold.
 * @param holding how many touching pairs remember what they have given to friction.
 * @param letGo how many times so far a vertex of a body that the solve carries came to be so far behind its pose, 4 cm, that it went
 * on through the cloth that held it. Cloth may stay caught there: take it from an earlier state, or let the body pass more gently.
 */
public class Searched(
    public val searches: Int,
    public val vertexPairs: Int,
    public val edgePairs: Int,
    public val failure: String?,
    public val steps: Int,
    public val forgotten: Int = 0,
    public val holding: Int = 0,
    public val letGo: Int = 0,
) {
    internal fun holding(forgotten: Int, holding: Int): Searched =
        Searched(searches, vertexPairs, edgePairs, failure, steps, forgotten, holding, letGo)
}
