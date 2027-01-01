package com.isycat.nedo.gpu

/**
 * The few pairs that can matter, sifted from the lists of the last search (lay.wgsl, wrap.wgsl, sift.wgsl), as in the
 * NeDO reference: O(N) for N primitives, whose boxes are made once, and O(P) comparisons of two boxes for the P listed
 * pairs that were near enough when they were found.
 *
 * @param points how many vertices the solve moves: the cloth's, and the body's where they are part of it.
 * @param reference where the mesh was when contacts were last searched.
 * @param positions where the mesh is now: the cloth's vertices, then the body's.
 * @param sharing whether those sifted for a move are also all that may touch after it, which saves sifting again.
 */
internal class GpuNear(
    private val make: Passes,
    private val search: GpuSearch,
    private val points: Int,
    private val reference: GpuBuffer,
    private val positions: GpuBuffer,
    val sharing: Boolean,
) : AutoCloseable {
    private val gpu = make.gpu

    /** The way each vertex moves. */
    val moves: GpuBuffer = gpu.buffer("moves", 16L * search.mesh.vertexCount)

    /** The boxes of all vertices, triangles and edges. */
    private val primitives = search.mesh.faceCount + search.mesh.edgeCount
    private val bounds = gpu.buffer("bounds", 16L * (search.mesh.vertexCount + maxOf(primitives, 1)))

    /** The pairs that matter. */
    var pairs: GpuBuffer = gpu.buffer("near pairs", NEAR * search.pairRoom)
        private set

    /** Gives [pairs] the room that the search's lists have now. Passes made before may no longer be recorded. */
    fun fit() {
        if (pairs.bytes >= NEAR * search.pairRoom) return
        pairs.close()
        pairs = gpu.buffer("near pairs", NEAR * search.pairRoom)
    }

    /** Where every vertex is, as [laying] and every other pass that lays vertices out leaves it. See spots.wgsl. */
    val spots: GpuBuffer get() = search.spots

    /** The pass that lays out where vertices are and how far they are from where [start] has them. */
    fun laying(start: GpuBuffer): Recorded = lay("touch", start, again = false)

    /** As [laying], for pairs that a move was sifted for, where [sharing]. */
    fun layingSpots(start: GpuBuffer): Recorded =
        over(null, points, Shaders.LAY_SPOTS, "lay_spots", "rrww", positions, start, search.spots, moves)

    /** The passes that list the pairs that may touch, once the vertices are laid out. */
    fun touching(): List<Recorded> = sift("touch", again = false)

    /** The passes that list the pairs that a move to [wanted] may take through each other. See [over] for [again]. */
    fun moving(wanted: GpuBuffer, again: Boolean): List<Recorded> = listOf(lay("move", wanted, again)) + sift("move", again)

    private fun lay(purpose: String, other: GpuBuffer, again: Boolean) = over(
        if (again) GpuSearch.OVER_POINTS else null, points, Shaders.LAY, "lay_$purpose", "rrrwwww",
        positions, other, reference, search.spots, moves, bounds, search.control,
    )

    private fun sift(purpose: String, again: Boolean): List<Recorded> = listOf(
        over(
            if (again) GpuSearch.OVER_PRIMITIVES else null, primitives, Shaders.WRAP, "wrap_$purpose", "rrwrr",
            search.net, search.spots, bounds, search.control, moves,
        ),
        overPairs(
            make.gpu.teamwork() + Shaders.BANDS + Shaders.SIFT, "sift_$purpose", "rrrww", again,
            bounds, search.vertexPairs, search.edgePairs, pairs, search.control,
        ),
    )

    /**
     * A pass whose invocations stride over [pairs].
     *
     * @param again whether it is to do something only if the move before it asked for a search.
     */
    fun overPairs(code: String, entry: String, uses: String, again: Boolean, vararg buffers: GpuBuffer): Recorded =
        over(if (again) GpuSearch.OVER_STRIDES else null, search.striders * GROUP, code, entry, uses, *buffers)

    /** A pass over [items] items, or over as many as the GPU allows the [kind] when there is one. */
    private fun over(kind: Int?, items: Int, code: String, entry: String, uses: String, vararg buffers: GpuBuffer): Recorded {
        val whole =
            "const TOUCHING_TOO: bool = $sharing;\n" + Shaders.ROOM + Shaders.CELLS + Shaders.SPOTS + Shaders.MARGINS + Shaders.DRIFT + code
        return if (kind == null) {
            make.pass(whole, entry, items, uses, *buffers)
        } else {
            make.counted(search.allowed, kind, whole, entry, uses, *buffers)
        }
    }

    override fun close(): Unit = listOf(moves, bounds, pairs).forEach { it.close() }

    private companion object {
        /** Bytes for a pair of each list that matters. */
        const val NEAR = 16L

        /** Invocations in a workgroup. */
        const val GROUP = 64
    }
}
