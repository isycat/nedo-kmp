package com.isycat.nedo.gpu

import com.isycat.nedo.sim.ClothModel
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

/** What is left out of the work on cloth that is only led along its way changes nothing for the rest: see [solveOnly]. */
class GpuLedTest {
    private val physics = Physics()
    private val settings = SolverSettings(iterations = 5, queryRadius = 0.008)

    @Test
    fun theSolvedPartFeelsTheSameForces(): GpuTestResult = gpuTest { gpu ->
        val (start, faces) = Sheets.layers(0.004, SIDE)
        val model = ClothModel.ofRestMesh(start, faces)
        val path = arrayListOf(start)
        fly(gpu, model, start) { solver, _ ->
            solver.take(gpu)
            path += suspendCoroutine { waiting -> solver.read { waiting.resume(it) } }.copyOf(start.size)
        }
        // Each sheet is solved on one side, and led where it went by itself on the other. In the middle of the run the sides change.
        var leftOut = 0
        fly(gpu, model, start) { solver, step ->
            val free = BooleanArray(model.vertexCount) { (it % SIDE < SIDE / 2) == (step <= STEPS / 2) }
            solver.solveOnly(free)
            solver.pin(path[step])
            val log = gpu.buffer("forces", 4L * 2 * start.size)
            solver.take(gpu) { encoder ->
                encoder.copy(solver.optimizer.gradient, log, 4L * start.size)
                solver.evaluate(encoder)
                encoder.copy(solver.optimizer.gradient, log, 4L * start.size, toOffset = 4L * start.size)
            }
            val forces = gpu.floats(log, 2 * start.size)
            log.close()
            val scale = maxOf(sqrt(start.indices.sumOf { (forces[it] * forces[it]).toDouble() } / start.size), LEAST)
            fun off(i: Int) = abs(forces[i] - forces[start.size + i]) / scale
            val worst = start.indices.filter { free[it / 3] }.maxOf { off(it) }
            assertTrue(worst < SAME, "a force on a solved vertex in step $step is $worst of the root mean square off")
            leftOut += start.indices.count { !free[it / 3] && off(it) > SAME }
            val x = suspendCoroutine { waiting -> solver.read { waiting.resume(it) } }
            assertEquals(0, Intersections(solver.search.mesh).count(x), "cloth passed through cloth in step $step")
            val far = start.indices.filter { !free[it / 3] }.maxOf { abs(x[it] - path[step][it]) }
            assertTrue(far < ASTRAY, "a led vertex is ${far * 1000} mm from its way in step $step")
        }
        println("led: $leftOut forces on led vertices were not worked out")
        assertTrue(leftOut > 0, "nothing was left out: the scene tests nothing")
    }

    private suspend fun fly(gpu: Gpu, model: ClothModel, start: DoubleArray, step: suspend (GpuSolver, Int) -> Unit) {
        val solver = GpuSolver(gpu, model, physics, settings, PublishedWeights.load(), start, Sheets.box(top = 0.98))
        solver.setVelocity(DoubleArray(start.size) { if (it % 3 == 1) -1.5 else 0.0 })
        for (number in 1..STEPS) step(solver, number)
        solver.close()
    }

    private companion object {
        const val SIDE = 16
        const val STEPS = 12
        const val LEAST = 1e-4
        const val SAME = 1e-3
        const val ASTRAY = 0.001
    }
}
