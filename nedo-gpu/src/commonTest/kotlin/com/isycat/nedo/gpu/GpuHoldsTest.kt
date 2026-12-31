package com.isycat.nedo.gpu

import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.sim.ClothSolver
import com.isycat.nedo.sim.ClothState
import com.isycat.nedo.sim.LearnedOptimizer
import com.isycat.nedo.sim.NeuralOptimizer
import com.isycat.nedo.sim.Physics
import com.isycat.nedo.sim.SolverSettings
import com.isycat.nedo.weights.PublishedWeights
import kotlin.coroutines.resume
import kotlin.coroutines.suspendCoroutine
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** Friction that holds between pairs of the cloth's and the body's triangles and edges, and the forces rest is judged by. */
class GpuHoldsTest {
    private val weights = PublishedWeights.load()
    private val settings = SolverSettings(iterations = SOLVED)
    private val holding = Physics(frictionHolds = true)

    private val start: DoubleArray
    private val faces: IntArray
    private val top: Double

    init {
        val scene = Sheets.resting(holding)
        start = scene.first
        faces = scene.second
        top = scene.third
    }
    private val model = ClothModel.ofRestMesh(start, faces)

    /** Every vertex sliding along x at half the speed below which friction fades. */
    private val sliding = DoubleArray(start.size) { if (it % 3 == 0) 0.5 * holding.frictionSpeed else 0.0 }

    private fun onTheProcessor(physics: Physics): Pair<ClothSolver, ClothState> {
        val solver = ClothSolver(model, physics, settings, NeuralOptimizer(LearnedOptimizer(weights)), Sheets.box(top))
        solver.pairContactStiffness = physics.bodyContactStiffness
        val state = ClothState(start)
        sliding.copyInto(state.velocity)
        return solver to state
    }

    private fun onTheGpu(gpu: Gpu): GpuSolver {
        val solver = GpuSolver(gpu, model, holding, settings, weights, start, Sheets.box(top))
        solver.pairContactStiffness = holding.bodyContactStiffness
        solver.setVelocity(sliding)
        return solver
    }

    private suspend fun step(gpu: Gpu, solver: GpuSolver): DoubleArray {
        val encoder = gpu.encoder()
        solver.step(encoder)
        encoder.submit()
        return suspendCoroutine { waiting -> solver.read { waiting.resume(it) } }
    }

    @Test
    fun slidingSheetsAreHeldOnTheGpuAsOnTheProcessor(): GpuTestResult = gpuTest { gpu ->
        val (reference, state) = onTheProcessor(holding)
        val (creeping, crept) = onTheProcessor(Physics())
        val solver = onTheGpu(gpu)
        var worst = 0.0
        repeat(STEPS) {
            reference.step(state)
            creeping.step(crept)
            val all = step(gpu, solver)
            worst = maxOf(worst, state.positions.indices.maxOf { abs(all[it] - state.positions[it]) })
        }
        val found = suspendCoroutine { waiting -> solver.searched { waiting.resume(it) } }
        val held = found.holding
        val forgotten = found.forgotten
        val matters = state.positions.indices.maxOf { abs(crept.positions[it] - state.positions[it]) }
        println(
            "after $STEPS steps the GPU's sheets are within $worst m of the processor's, with $held pairs held. " +
                "Friction that does not hold would leave them $matters m away",
        )
        assertTrue(held > 0, "no pair is held")
        assertEquals(0, forgotten, "pairs had no room to be held")
        assertTrue(worst < CLOSE, "the sheets are $worst m apart")
        assertTrue(matters > MATTERS * worst, "holding moves the sheets by only $matters m: the scene tests too little")
        solver.close()
    }

    @Test
    fun restIsJudgedOnTheGpuByTheForcesTheProcessorFinds(): GpuTestResult = gpuTest { gpu ->
        // One step on the GPU, and then the forces left on the cloth where that step put it, from the GPU and from a
        // solver on the processor that is given the same positions and speeds.
        val solver = onTheGpu(gpu)
        val encoder = gpu.encoder()
        solver.step(encoder)
        solver.rest(encoder)
        encoder.submit()
        val all = suspendCoroutine { waiting -> solver.read { waiting.resume(it) } }
        val (found, speeds) = suspendCoroutine { waiting -> solver.readRest { forces, velocity -> waiting.resume(forces to velocity) } }
        val (reference, state) = onTheProcessor(holding)
        all.copyInto(state.positions, 0, 0, start.size)
        speeds.copyInto(state.velocity)
        val expected = DoubleArray(start.size)
        reference.restForces(state, expected)
        // The same with the cloth standing still: what is left without the friction of the last step's slide.
        state.velocity.fill(0.0)
        val still = DoubleArray(start.size)
        reference.restForces(state, still)
        // Contact carries each vertex's weight, and what is left over is far smaller: the weight is the measure.
        val weight = model.mass.max() * holding.gravity
        val apart = expected.indices.maxOf { abs(found[it] - expected[it]) } / weight
        val friction = expected.indices.maxOf { abs(still[it] - expected[it]) } / weight
        println("the forces rest is judged by differ by $apart of a vertex's weight of $weight N, and friction is $friction of it")
        assertTrue(apart < FORCE, "the forces differ by $apart of a vertex's weight")
        assertTrue(friction > MATTERS * apart, "friction is only $friction of a vertex's weight: the scene tests too little")
        solver.close()
    }

    private companion object {
        const val STEPS = 6

        /** Proposals a step for which two solvers can be compared: see `GpuContactTest`. */
        const val SOLVED = 120

        /** How near the two solvers must stay, m: a hundredth of the contact radius. Measured: 7e-7 m. */
        const val CLOSE = 2e-5

        /**
         * How near the forces must be, as a share of a vertex's weight. The rule that judges rest allows a vertex
         * a leftover force of its weight times the distance that shows over its width, a tenth of its weight for a
         * millimetre on these sheets: this is a fiftieth of that. Measured: 3e-4 to 5e-4, from depths of contact
         * of a hundredth of the contact radius, which 32-bit floats know to a few parts in a hundred thousand.
         */
        const val FORCE = 2e-3

        /** What is tested must change the answer by this many times the difference that is allowed. */
        const val MATTERS = 10
    }
}
