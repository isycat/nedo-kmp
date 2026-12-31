package com.isycat.nedo.sim

import com.isycat.nedo.weights.PublishedWeights
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class SolverTest {
    private val network = LearnedOptimizer(PublishedWeights.load())

    @Test
    fun clothInFreeFallFallsAsGravitySays() {
        val sheet = Sheet(4, 4, 0.02, height = 1.0)
        val model = ClothModel.ofRestMesh(sheet.positions, sheet.faces)
        val physics = Physics()
        val solver = ClothSolver(model, physics, SolverSettings(iterations = 10), NeuralOptimizer(network))
        val state = ClothState(sheet.positions)
        val steps = 30
        repeat(steps) { solver.step(state) }
        // Backward Euler from rest: after n steps a body has fallen g dt² n (n + 1) / 2.
        val fallen = physics.gravity * physics.dt * physics.dt * steps * (steps + 1) / 2
        for (v in 0 until model.vertexCount) {
            assertEquals(1.0 - fallen, state.positions[3 * v + 1], 0.02 * fallen, "height of vertex $v")
            assertEquals(sheet.positions[3 * v], state.positions[3 * v], 1e-4, "the sheet keeps its shape as it falls")
        }
    }

    @Test
    fun aSheetDroppedOnABallDrapesOverItAndNeverPassesThroughIt() {
        val radius = 0.1
        val ball = Ball(radius, cuts = 2)
        val sheet = Sheet(12, 12, 0.02, height = radius + 0.01)
        for (v in 0 until sheet.vertexCount) {
            sheet.positions[3 * v] -= 0.12
            sheet.positions[3 * v + 2] -= 0.12
        }
        val model = ClothModel.ofRestMesh(sheet.positions, sheet.faces)
        val collider = Collider(ball.positions, ball.faces)
        val solver = ClothSolver(model, Physics(), SolverSettings(iterations = 5), NeuralOptimizer(network), collider)
        val state = ClothState(sheet.positions)
        val intersections = Intersections(solver.mesh)
        val joint = DoubleArray(3 * solver.mesh.vertexCount)
        ball.positions.copyInto(joint, 3 * model.vertexCount)
        var lowestCorner = Double.POSITIVE_INFINITY
        var searches = 0
        repeat(150) { step ->
            val report = solver.step(state)
            searches += report.searches
            state.positions.copyInto(joint)
            assertEquals(
                0,
                intersections.count(joint),
                "step $step: edge ${intersections.firstEdge} meets triangle ${intersections.firstFace}",
            )
            assertTrue(state.positions.all { it.isFinite() && abs(it) < 10.0 }, "step $step: the cloth flew apart")
            lowestCorner = state.positions[1]
        }
        // The flat faces of the ball lie a little inside its radius. No cloth vertex may be deeper than that.
        val inner = radius * 0.97
        for (v in 0 until model.vertexCount) {
            val distance = sqrt((0 until 3).sumOf { state.positions[3 * v + it] * state.positions[3 * v + it] })
            assertTrue(distance > inner, "vertex $v is ${distance * 1000} mm from the centre of a ${radius * 1000} mm ball")
        }
        val top = state.positions[3 * sheet.index(6, 6) + 1]
        assertTrue(top > radius * 0.97 && top < radius + 0.01, "the middle of the sheet rests on top of the ball, at $top")
        assertTrue(lowestCorner < radius - 0.03, "the corners hang down past the top of the ball, at $lowestCorner")
        println("ball drape: $searches contact searches in 150 steps, corner at $lowestCorner, middle at $top")
    }

    /** A sheet hung by two corners, with soft bending so that it sags into folds. */
    private fun hanging(optimizer: Optimizer, iterations: Int, damping: Double): Pair<ClothSolver, ClothState> {
        val sheet = Sheet(6, 6, 0.02)
        val pinned = BooleanArray(sheet.vertexCount)
        pinned[sheet.index(0, 0)] = true
        pinned[sheet.index(6, 0)] = true
        val model = ClothModel.ofRestMesh(sheet.positions, sheet.faces, pinned = pinned)
        val solver = ClothSolver(model, Physics(dampingRate = damping), SolverSettings(iterations = iterations), optimizer)
        return solver to ClothState(sheet.positions)
    }

    @Test
    fun newtonSolvesEveryStepUntilNoForceIsLeft() {
        val (solver, state) = hanging(NewtonOptimizer(), iterations = 6, damping = 0.0)
        val weight = solver.model.mass.max() * solver.physics.gravity
        var worst = 0.0
        repeat(20) { worst = maxOf(worst, solver.step(state).force) }
        // The force is read before the last of the six proposals, so it shows what five proposals left.
        assertTrue(worst < 1e-4 * weight, "the largest force left on a vertex was ${worst / weight} of its weight")
    }

    @Test
    fun theLearnedOptimizerAndNewtonHangTheSameSheetTheSameWay() {
        val (exact, exactState) = hanging(NewtonOptimizer(), iterations = 4, damping = 8.0)
        val (learned, learnedState) = hanging(NeuralOptimizer(network), iterations = 15, damping = 8.0)
        repeat(300) {
            exact.step(exactState)
            learned.step(learnedState)
        }
        var apart = 0.0
        var sag = 0.0
        for (i in exactState.positions.indices) apart = maxOf(apart, abs(exactState.positions[i] - learnedState.positions[i]))
        for (v in 0 until exact.model.vertexCount) sag = maxOf(sag, -exactState.positions[3 * v + 1])
        assertTrue(sag > 0.08, "the sheet is meant to hang down, and its lowest point is $sag below the pins")
        assertTrue(apart < 0.002, "the two optimizers leave the sheet ${apart * 1000} mm apart after one second")
        println("hanging sheet: learned and Newton agree within ${apart * 1000} mm, sag $sag")
    }
}
