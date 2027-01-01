package com.isycat.nedo.gpu

import com.isycat.nedo.sim.ClothMaterial
import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.sim.Physics
import com.isycat.nedo.sim.SolverSettings
import com.isycat.nedo.sim.Stage
import com.isycat.nedo.weights.PublishedWeights
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class GpuGoOnTest {
    private val rough = SolverSettings(iterations = 3)
    private val careful = rough.copy(iterations = 9, tolerance = 1e-9)

    /** A simulation goes on with more proposals as one that is started where it was by then. */
    @Test
    fun goingOnWithMoreProposalsIsAsGoodAsStartingAnew(): GpuTestResult = gpuTest { gpu ->
        val side = 9
        val rest = DoubleArray(3 * side * side)
        for (v in 0 until side * side) {
            rest[3 * v] = v % side * 0.02
            rest[3 * v + 2] = v / side * 0.02
        }
        val faces = (0 until (side - 1) * (side - 1)).flatMap {
            val a = it / (side - 1) * side + it % (side - 1)
            listOf(a, a + side, a + 1, a + 1, a + side, a + side + 1)
        }.toIntArray()
        val model = ClothModel.ofRestMesh(rest, faces, ClothMaterial(), BooleanArray(side * side) { it == 0 || it == side - 1 })
        val simulator = GpuSimulator(gpu, PublishedWeights.load(), stepsALook = 1)
        fun begun(from: DoubleArray, settings: SolverSettings) = simulator.start(Stage(model, Physics(), settings, from))
        begun(rest, rough).use { simulation ->
            assertFalse(simulation.goOnWith(careful), "nothing has begun that it could go on from")
            var steps = 0
            while (steps < 20) steps = simulation.advance().steps
            assertFalse(simulation.goOnWith(careful.copy(queryRadius = 0.01)), "contacts are listed for one distance")
            assertTrue(simulation.goOnWith(careful))
            // One look was under way, and is not told of, but the cloth is where its step took it.
            val first = simulation.advance()
            assertTrue(first.steps > steps + 1, "step ${first.steps} was solved with the settings before")
            // Gravity has had one step since the cloth was still.
            val most = first.velocity.maxOf { abs(it) }
            assertTrue(most < 2 * GRAVITY * Physics().dt, "the cloth goes on at $most m/s")
            val anew = begun(first.positions, careful).use { it.advance() }
            val again = simulation.run {
                check(goOnWith(careful))
                // As above, a step is under way.
                advance()
            }
            val apart = anew.positions.indices.maxOf { abs(anew.positions[it] - again.positions[it]) }
            assertTrue(apart < 1e-3, "$apart m apart")
        }
    }

    private companion object {
        const val GRAVITY = 9.81
    }
}
