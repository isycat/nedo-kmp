package com.isycat.nedo.gpu

import com.isycat.nedo.sim.ContactDetector
import com.isycat.nedo.sim.ContactFilter
import com.isycat.nedo.sim.ContactPairs
import com.isycat.nedo.sim.SolverSettings
import kotlin.test.assertEquals

/**
 * Compares the pairs that a search on [gpu] has listed with every pair that the processor finds where the vertices were searched: none may
 * be missing, and none there twice.
 */
internal class ListCheck(private val gpu: Gpu, private val settings: SolverSettings) {
    /**
     * @param pairs how many pairs there have to be.
     * @param roomy how many vertices have extra room. See room.wgsl.
     * @param again how many were searched for again since all were, and [few] how many searches have been for only a few. See few.wgsl.
     */
    class Checked(val pairs: Int, val roomy: Int, val again: Int, val few: Int)

    /** Checks the lists that [found] tells of. Nothing may have moved since the last step ended. */
    suspend fun check(solver: GpuSolver, found: Searched, name: String): Checked {
        val model = solver.model
        val mesh = solver.search.mesh
        val count = mesh.vertexCount
        val numbers = gpu.ints(solver.reference, 7 * count)
        val places = Points.unpack(numbers.copyOf(6 * count))
        val noted = numbers.copyOfRange(6 * count, 7 * count)
        val levels = IntArray(count) { noted[it] and LEVEL }
        val query = solver.search.query
        val reach = settings.gamma * query / 2
        val detector = ContactDetector(
            mesh,
            ContactFilter.of(model.topology, 1, model.stitches),
            settings.selfContact,
            ContactFilter.of(model.topology, settings.filterRings, model.stitches),
        )
        fun extra(vararg vertices: Int) = (1 shl vertices.maxOf { levels[it] }) - 1

        fun name(first: Int, second: Int) = (first.toLong() shl 32) or second.toLong()

        val vertexNeeded = HashSet<Long>()
        val edgeNeeded = HashSet<Long>()
        for (extras in listOf(0, 1, 2, 3, 4, 6, 7, 8, 10, 14).filter { it <= 2 * (1 shl levels.max()) - 2 }) {
            val pairs = ContactPairs()
            detector.detect(places, (query + extras * reach) * (1 - EDGE), pairs)
            for (p in 0 until pairs.vertexFaceCount) {
                val f = 3 * pairs.face[p]
                val room = extra(pairs.vertex[p]) + extra(mesh.faces[f], mesh.faces[f + 1], mesh.faces[f + 2])
                if (room == extras) vertexNeeded.add(name(pairs.vertex[p], pairs.face[p]))
            }
            for (p in 0 until pairs.edgeEdgeCount) {
                val a = 2 * pairs.firstEdge[p]
                val b = 2 * pairs.secondEdge[p]
                val room = extra(mesh.edges[a], mesh.edges[a + 1]) + extra(mesh.edges[b], mesh.edges[b + 1])
                if (room == extras) edgeNeeded.add(name(pairs.firstEdge[p], pairs.secondEdge[p]))
            }
        }
        // What the bands have of primitives that were searched for again since is passed over, and what lies behind the bands counts.
        val control = gpu.ints(solver.search.control, GpuSearch.CONTROL)

        fun again(corners: IntArray, size: Int, primitive: Int) = (0 until size).any {
            noted[corners[size * primitive + it]] and AGAIN != 0
        }

        fun listed(list: IntArray, bands: Int, kind: String, isAgain: (Int, Int) -> Boolean): Set<Long> {
            val names = (0 until list.size / 2).mapNotNull {
                val other = list[2 * it + 1] and GpuSearch.PUSHES.inv()
                name(list[2 * it], other).takeIf { _ -> it >= bands || !isAgain(list[2 * it], other) }
            }
            assertEquals(names.size, names.toSet().size, "$name: pairs of $kind are listed twice")
            return names.toSet()
        }
        val vertexListed =
            listed(read(solver.search.vertexPairs, found.vertexPairs), control[VERTEX_BANDS_END], "a vertex and a triangle") {
                    v,
                    f,
                ->
                noted[v] and AGAIN != 0 || again(mesh.faces, 3, f)
            }
        val edgeListed = listed(read(solver.search.edgePairs, found.edgePairs), control[EDGE_BANDS_END], "edges") { a, b ->
            again(mesh.edges, 2, a) || again(mesh.edges, 2, b)
        }
        assertEquals(
            0,
            vertexNeeded.count { it !in vertexListed },
            "$name: pairs of a vertex and a triangle missed, of ${vertexNeeded.size}",
        )
        assertEquals(0, edgeNeeded.count { it !in edgeListed }, "$name: pairs of edges missed, of ${edgeNeeded.size}")
        return Checked(
            vertexNeeded.size + edgeNeeded.size,
            levels.count {
                it > 0
            },
            noted.count { it and AGAIN != 0 },
            control[GpuSearch.CONTROL_FEW_SEARCHES],
        )
    }

    private suspend fun read(list: GpuBuffer, pairs: Int) = if (pairs == 0) IntArray(0) else gpu.ints(list, 2 * pairs)

    private companion object {
        /** What is noted of a vertex: its level, and whether it was searched for again. See room.wgsl. */
        const val LEVEL = 3
        const val AGAIN = 4

        /** Where the numbers the GPU keeps say how many pairs of each list are in bands. See cells.wgsl. */
        const val VERTEX_BANDS_END = 31
        const val EDGE_BANDS_END = 47

        /** The share of the search distance within which rounding may leave a pair out. */
        const val EDGE = 1e-4
    }
}
