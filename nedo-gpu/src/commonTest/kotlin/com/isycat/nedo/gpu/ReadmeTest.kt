package com.isycat.nedo.gpu

import com.isycat.nedo.sim.ClothMaterial
import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.sim.Physics
import com.isycat.nedo.sim.SolverSettings
import com.isycat.nedo.sim.Stage
import com.isycat.nedo.weights.PublishedWeights
import kotlin.test.Test
import kotlin.test.assertTrue

/** The example in README.md, which is to be kept the same as this. */
class ReadmeTest {
    @Test
    fun aSheetPinnedAtTwoCornersSwingsDown(): GpuTestResult = gpuTest { gpu ->
        // A sheet of 21 by 21 vertices, 2 cm apart, lying flat and held at two corners.
        val side = 21
        val rest = DoubleArray(3 * side * side)
        for (v in 0 until side * side) {
            rest[3 * v] = v % side * 0.02
            rest[3 * v + 2] = v / side * 0.02
        }
        val faces = (0 until (side - 1) * (side - 1)).flatMap {
            val a = it / (side - 1) * side + it % (side - 1)
            listOf(a, a + side, a + 1, a + 1, a + side, a + side + 1)
        }.toIntArray()
        val pinned = BooleanArray(side * side) { it == 0 || it == side - 1 }

        val model = ClothModel.ofRestMesh(rest, faces, ClothMaterial(density = 0.2, shear = 10.0, area = 20.0, bend = 1e-3), pinned)
        val simulator = GpuSimulator(gpu, PublishedWeights.load())
        simulator.start(Stage(model, Physics(), SolverSettings(iterations = 5), positions = rest)).use { simulation ->
            var cloth = simulation.advance()
            while (cloth.steps < 30) cloth = simulation.advance()
            println("after ${cloth.steps} steps the far corner is at y = ${cloth.positions[cloth.positions.size - 2]}")
            assertTrue(cloth.positions[cloth.positions.size - 2] < -0.01)
        }
    }
}
