package com.isycat.nedo.gpu

import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.sim.ContactDetector
import com.isycat.nedo.sim.ContactFilter
import com.isycat.nedo.sim.ContactPairs
import com.isycat.nedo.sim.Intersections
import com.isycat.nedo.sim.Physics
import com.isycat.nedo.sim.SolverSettings
import com.isycat.nedo.weights.PublishedWeights
import kotlin.coroutines.resume
import kotlin.coroutines.suspendCoroutine
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** Cloth that flies together needs few searches, and what is searched seldom is searched in full: see carry.wgsl and room.wgsl. */
class GpuCarryTest {
    private val physics = Physics()
    private val settings = SolverSettings(iterations = 5, queryRadius = 0.008, filterRings = 1, bodyAsPlanes = true, reuseContacts = true)

    @Test
    fun sheetsThatFlyTogetherAreSearchedSeldomAndInFull(): GpuTestResult = gpuTest { gpu ->
        // Both sheets fall onto a box at 1.5 m/s, 5 mm a step, but for a corner of the upper one, which is flung aside.
        val searches = fly(gpu, "together", box = 0.955) { v, axis ->
            val flung = v >= SIDE * SIDE && (v - SIDE * SIDE) % SIDE < 3 && (v - SIDE * SIDE) / SIDE < 3
            if (axis == 1) -1.5 + (if (flung) 0.5 else 0.0) else 0.0
        }
        assertTrue(searches.levels > 0, "no vertex was given extra room: the scene tests too little")
        assertTrue(searches.inTheAir < IN_THE_AIR - 1, "${searches.inTheAir} searches in the first $IN_THE_AIR steps")
    }

    @Test
    fun sheetsThrownAtEachOtherStayApartAndAreSearchedInFull(): GpuTestResult = gpuTest { gpu ->
        fly(gpu, "at each other", box = 0.955) { v, axis ->
            if (axis == 1) (if (v < SIDE * SIDE) 1.5 else -1.5) else 0.0
        }
    }

    private class Flown(val inTheAir: Int, val levels: Int)

    private suspend fun fly(gpu: Gpu, name: String, box: Double, velocity: (Int, Int) -> Double): Flown {
        val (start, faces) = Sheets.layers(0.004, SIDE)
        val model = ClothModel.ofRestMesh(start, faces)
        val solver = GpuSolver(gpu, model, physics, settings, PublishedWeights.load(), start, Sheets.box(top = box))
        solver.setVelocity(DoubleArray(start.size) { velocity(it / 3, it % 3) })
        val crossings = Intersections(solver.search.mesh)
        val log = gpu.buffer("forces", 4L * 2 * start.size)
        var searches = 0
        var most = 0
        var inTheAir = 0
        for (step in 1..STEPS) {
            val (found, _) = solver.take(gpu) { encoder ->
                // The forces of the pairs that were sifted for the move, and of those that are sifted where it has ended.
                encoder.copy(solver.optimizer.gradient, log, 4L * start.size)
                solver.evaluate(encoder)
                encoder.copy(solver.optimizer.gradient, log, 4L * start.size, toOffset = 4L * start.size)
            }
            val x = suspendCoroutine { waiting -> solver.read { waiting.resume(it) } }
            assertEquals(0, crossings.count(x), "$name: cloth passed through cloth in step $step")
            val forces = gpu.floats(log, 2 * start.size)
            val scale = maxOf(sqrt(start.indices.sumOf { (forces[it] * forces[it]).toDouble() } / start.size), LEAST)
            val off = start.indices.maxOf { abs(forces[it] - forces[start.size + it]) } / scale
            assertTrue(off < SAME, "$name: a force in step $step is $off of the root mean square off")
            if (found.searches > searches) {
                searches = found.searches
                println("$name: $searches searches after step $step")
                most = maxOf(most, checkLists(gpu, solver, model, found, "$name, step $step"))
            }
            if (step == IN_THE_AIR) inTheAir = searches
        }
        println("$name: $searches searches in $STEPS steps, at most $most vertices with extra room")
        log.close()
        solver.close()
        return Flown(inTheAir, most)
    }

    /** Checks the lists against every pair the processor finds where the vertices were searched, and counts those with extra room. */
    private suspend fun checkLists(gpu: Gpu, solver: GpuSolver, model: ClothModel, found: Searched, name: String): Int {
        val count = model.vertexCount
        val numbers = gpu.ints(solver.reference, 7 * count)
        val places = Points.unpack(numbers.copyOf(6 * count))
        val levels = numbers.copyOfRange(6 * count, 7 * count)
        val mesh = solver.search.mesh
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
        fun listed(list: IntArray) = (0 until list.size / 2).mapTo(HashSet()) {
            name(
                list[2 * it],
                list[2 * it + 1] and GpuSearch.PUSHES.inv(),
            )
        }
        val vertexListed = listed(gpu.ints(solver.search.vertexPairs, 2 * found.vertexPairs))
        val edgeListed = listed(gpu.ints(solver.search.edgePairs, 2 * found.edgePairs))
        assertEquals(
            0,
            vertexNeeded.count {
                it !in vertexListed
            },
            "$name: pairs of a vertex and a triangle missed, of ${vertexNeeded.size}",
        )
        assertEquals(0, edgeNeeded.count { it !in edgeListed }, "$name: pairs of edges missed, of ${edgeNeeded.size}")
        return levels.count { it > 0 }
    }

    private companion object {
        const val SIDE = 16
        const val STEPS = 16

        /** The steps before the sheets come to the box. */
        const val IN_THE_AIR = 7

        /** The share of the search distance within which rounding may leave a pair out. */
        const val EDGE = 1e-4

        /** How far two sums of the same forces, added up in another order, may be apart, and the least force they are measured by, N. */
        const val SAME = 1e-3
        const val LEAST = 1e-4
    }
}
