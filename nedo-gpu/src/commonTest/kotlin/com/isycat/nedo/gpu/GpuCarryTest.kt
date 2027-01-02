package com.isycat.nedo.gpu

import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.sim.Collider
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

    /**
     * A figure rises at 1 m/s, 3.3 mm a step, and cloth with it, held between two parts of it that leave a millimeter on either side. The
     * cloth can let it go on by no more than a share of that at a time, and must not hold it back.
     */
    @Test
    fun clothPinchedByAFigureDoesNotHoldItBack(): GpuTestResult = gpuTest { gpu ->
        val (start, faces) = Sheets.layers(0.0015, SIDE)
        val below = Sheets.box(top = 0.999)
        val corners = below.next.size / 3
        fun figure(risen: Double) = DoubleArray(6 * corners) {
            val at = below.next[it % (3 * corners)]
            at + (if (it % 3 == 1) risen + (if (it >= 3 * corners) PINCHED else 0.0) else 0.0)
        }
        val triangles = below.topology.faces
        val body = Collider(figure(0.0), triangles + IntArray(triangles.size) { triangles[it] + corners })
        val model = ClothModel.ofRestMesh(start, faces)
        val solver = GpuSolver(gpu, model, physics, SolverSettings(queryRadius = 0.008), PublishedWeights.load(), start, body)
        solver.setVelocity(DoubleArray(start.size) { if (it % 3 == 1) RISE / physics.dt else 0.0 })
        val crossings = Intersections(solver.search.mesh)
        var behind = 0.0
        for (step in 1..RISING) {
            body.moveTo(figure((step - 1) * RISE), figure(step * RISE))
            solver.moveCollider()
            solver.take(gpu)
            val x = suspendCoroutine { waiting -> solver.read { waiting.resume(it) } }
            assertEquals(0, crossings.count(x), "something passed through the cloth or the figure in step $step")
            val told = figure(step * RISE)
            behind = maxOf(behind, told.indices.maxOf { abs(x[start.size + it] - told[it]) })
        }
        println("pinched: the figure was at most ${behind * 1000} mm behind")
        assertTrue(behind < HELD_BACK, "the cloth held the figure back by ${behind * 1000} mm")
        solver.close()
    }

    /** Cloth that is held where it is stops a figure that rises through it, and lets go of it before its triangles grow long. */
    @Test
    fun aFigureIsHeldBackOnlySoFar(): GpuTestResult = gpuTest { gpu ->
        val (start, faces) = Sheets.layers(0.0015, SIDE)
        val figure = Sheets.box(top = 0.998)
        val still = figure.next.copyOf()
        fun risen(step: Int) = DoubleArray(still.size) { still[it] + (if (it % 3 == 1) step * RISE else 0.0) }
        val model = ClothModel.ofRestMesh(start, faces, pinned = BooleanArray(start.size / 3) { true })
        val solver = GpuSolver(gpu, model, physics, SolverSettings(queryRadius = 0.008), PublishedWeights.load(), start, figure)
        var letGo = 0
        val behind = (1..THROUGH).map { step ->
            figure.moveTo(risen(step - 1), risen(step))
            solver.moveCollider()
            letGo = solver.take(gpu).first.letGo
            val x = suspendCoroutine { waiting -> solver.read { waiting.resume(it) } }
            val told = risen(step)
            told.indices.maxOf { abs(x[start.size + it] - told[it]) }
        }
        println("held: the figure was at most ${behind.max() * 1000} mm behind, and ${behind.last() * 1000} mm at the end")
        assertTrue(behind.max() > LET_GO, "the cloth never held the figure: the scene tests nothing")
        assertTrue(behind.max() < LET_GO + 2 * RISE, "the figure was ${behind.max() * 1000} mm behind")
        assertTrue(letGo in 1..still.size, "$letGo vertices went through the cloth")
        solver.close()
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
        var few = 0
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
                val lists = ListCheck(gpu, settings).check(solver, found, "$name, step $step")
                most = maxOf(most, lists.roomy)
                few = lists.few
            }
            if (step == IN_THE_AIR) inTheAir = searches
        }
        println("$name: $searches searches in $STEPS steps, $few of them for only a few, at most $most vertices with extra room")
        log.close()
        solver.close()
        return Flown(inTheAir, most)
    }

    private companion object {
        const val SIDE = 16
        const val STEPS = 16

        /** The steps before the sheets come to the box. */
        const val IN_THE_AIR = 7

        /** How far the figure rises in a step, how far its two parts are apart, and how far it may be behind, m. */
        const val RISE = 1.0 / 300
        const val PINCHED = 0.0525
        const val HELD_BACK = 0.0001
        const val RISING = 12
        const val THROUGH = 48

        /** How far two sums of the same forces, added up in another order, may be apart, and the least force they are measured by, N. */
        const val SAME = 1e-3
        const val LEAST = 1e-4
    }
}
