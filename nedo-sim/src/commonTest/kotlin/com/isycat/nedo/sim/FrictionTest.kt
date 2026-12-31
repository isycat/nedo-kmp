package com.isycat.nedo.sim

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class FrictionTest {
    /** A slab whose top face passes through the origin and slopes down toward +x by [tilt] radians. */
    private fun slab(tilt: Double): Collider {
        val corners = DoubleArray(24)
        for (corner in 0 until 8) {
            val x = if (corner and 1 == 0) -SLAB else SLAB
            val y = if (corner and 2 == 0) -THICKNESS else 0.0
            corners[3 * corner] = x * cos(tilt) + y * sin(tilt)
            corners[3 * corner + 1] = -x * sin(tilt) + y * cos(tilt)
            corners[3 * corner + 2] = if (corner and 4 == 0) -SLAB else SLAB
        }
        val faces = intArrayOf(
            2, 6, 7, 2, 7, 3, 0, 1, 5, 0, 5, 4, 0, 4, 6, 0, 6, 2,
            1, 3, 7, 1, 7, 5, 0, 2, 3, 0, 3, 1, 4, 5, 7, 4, 7, 6,
        )
        return Collider(corners, faces)
    }

    /** Lays a sheet on the slab, lets it settle for a second, and returns how far it moves in the second after. */
    private fun slideOnSlope(tilt: Double, holds: Boolean): Double {
        val sheet = Sheet(6, 6, 0.02)
        val flat = sheet.positions.copyOf()
        for (v in 0 until sheet.vertexCount) {
            val x = flat[3 * v] - 0.06
            val y = 0.001
            sheet.positions[3 * v] = x * cos(tilt) + y * sin(tilt)
            sheet.positions[3 * v + 1] = -x * sin(tilt) + y * cos(tilt)
            sheet.positions[3 * v + 2] = flat[3 * v + 2] - 0.06
        }
        val model = ClothModel.ofRestMesh(sheet.positions, sheet.faces)
        val physics = Physics(dt = DT, dampingRate = DAMPING, frictionHolds = holds)
        // Each step is solved to a millionth of a vertex's weight.
        val settings = SolverSettings(iterations = 12, tolerance = 1e-6 * model.mass[0] * physics.gravity)
        val solver = ClothSolver(model, physics, settings, NewtonOptimizer(), slab(tilt))
        val state = ClothState(sheet.positions)
        repeat(30) { solver.step(state) }
        val settled = state.positions.copyOf()
        repeat(30) { solver.step(state) }
        var moved = 0.0
        for (i in settled.indices) moved += (state.positions[i] - settled[i]) * (state.positions[i] - settled[i])
        return sqrt(moved / sheet.vertexCount)
    }

    @Test
    fun frictionThatHoldsKeepsClothStillOnAGentleSlope() {
        // Friction of 0.6 holds on slopes up to 31 degrees.
        val gentle = 20.0 * PI / 180
        val held = slideOnSlope(gentle, holds = true)
        val creeping = slideOnSlope(gentle, holds = false)
        println("on a 20 degree slope the sheet moves $held m in a second when friction holds and $creeping m when it does not")
        // Held cloth gives less than the sliding distance, a third of a millimetre here, once and for all.
        assertTrue(held < 1e-5, "the held sheet moved $held m")
        // The reference's friction lets it creep at a share of the sliding speed of 10 mm/s.
        assertTrue(creeping > 1e-3 && creeping < 1e-2, "the sheet that is not held moved $creeping m")
    }

    /**
     * Lays a sheet on a larger one that is pinned in place at a slope, lets it settle for a second, and returns how
     * far it moves in the second after. Only contact between cloth and cloth holds it.
     */
    private fun slideOnCloth(tilt: Double, holds: Boolean): Double {
        val under = Sheet(8, 8, 0.02)
        val over = Sheet(4, 4, 0.02)
        val positions = DoubleArray(under.positions.size + over.positions.size)
        for (v in 0 until under.vertexCount + over.vertexCount) {
            val lower = v < under.vertexCount
            val flat = if (lower) under.positions else over.positions
            val from = if (lower) 3 * v else 3 * (v - under.vertexCount)
            val x = flat[from] - if (lower) 0.08 else 0.04
            val y = if (lower) 0.0 else 0.001
            positions[3 * v] = x * cos(tilt) + y * sin(tilt)
            positions[3 * v + 1] = -x * sin(tilt) + y * cos(tilt)
            // Shifted a third of a triangle, so that no vertex lies straight above another.
            positions[3 * v + 2] = flat[from + 2] - if (lower) 0.08 else 0.033
        }
        val faces = under.faces + IntArray(over.faces.size) { over.faces[it] + under.vertexCount }
        val model = ClothModel.ofRestMesh(positions, faces, pinned = BooleanArray(positions.size / 3) { it < under.vertexCount })
        val physics = Physics(dt = DT, dampingRate = DAMPING, frictionHolds = holds)
        val settings = SolverSettings(iterations = 12, tolerance = 1e-6 * model.mass.last() * physics.gravity)
        val solver = ClothSolver(model, physics, settings, NewtonOptimizer())
        val state = ClothState(positions)
        repeat(30) { solver.step(state) }
        val settled = state.positions.copyOf()
        repeat(30) { solver.step(state) }
        var moved = 0.0
        for (i in settled.indices) moved += (state.positions[i] - settled[i]) * (state.positions[i] - settled[i])
        return sqrt(moved / over.vertexCount)
    }

    @Test
    fun frictionThatHoldsKeepsClothStillOnSlopingCloth() {
        val gentle = 20.0 * PI / 180
        val held = slideOnCloth(gentle, holds = true)
        val creeping = slideOnCloth(gentle, holds = false)
        println("on cloth sloping 20 degrees the sheet moves $held m in a second when friction holds and $creeping m when it does not")
        assertTrue(held < 1e-5, "the held sheet moved $held m")
        assertTrue(creeping > 1e-3 && creeping < 1e-2, "the sheet that is not held moved $creeping m")
    }

    @Test
    fun clothStillSlidesDownASlopeTooSteepToHoldIt() {
        val steep = 45.0 * PI / 180
        val held = slideOnSlope(steep, holds = true)
        val free = slideOnSlope(steep, holds = false)
        println("on a 45 degree slope the sheet moves $held m in a second when friction holds and $free m when it does not")
        // Gravity along the slope less friction speeds the sheet up by g (sin - 0.6 cos) each second, and damping
        // takes the share 1 - exp(-rate dt) of its speed each step. The two balance at the speed it slides at.
        val push = Physics().gravity * (sin(steep) - Physics().bodyFriction * cos(steep))
        val expected = push * DT / (1.0 - exp(-DAMPING * DT))
        assertEquals(expected, held, 0.01 * expected)
        assertEquals(expected, free, 0.01 * expected)
    }

    private companion object {
        const val SLAB = 0.5
        const val DT = 1.0 / 30
        const val DAMPING = 30.0
        const val THICKNESS = 0.05
    }
}
