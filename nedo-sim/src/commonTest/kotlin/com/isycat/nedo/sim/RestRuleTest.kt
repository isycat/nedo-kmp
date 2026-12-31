package com.isycat.nedo.sim

import kotlin.math.sqrt
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class RestRuleTest {
    private val sheet = Sheet(12, 12, 0.025, 1.0)

    private fun hanging(): ClothModel {
        val pinned = BooleanArray(sheet.vertexCount) { it == sheet.index(0, 0) || it == sheet.index(12, 0) }
        return ClothModel.ofRestMesh(sheet.positions, sheet.faces, ClothMaterial(), pinned)
    }

    @Test
    fun clothInFreeFallIsNotAtRestThoughEveryStepIsSolved() {
        val model = ClothModel.ofRestMesh(sheet.positions, sheet.faces)
        val solver = ClothSolver(model, Physics(), SolverSettings(iterations = 3), NewtonOptimizer())
        val state = ClothState(sheet.positions)
        var solved = 0.0
        repeat(5) { solved = solver.step(state).force }
        val forces = DoubleArray(3 * model.vertexCount)
        solver.restForces(state, forces)
        val rest = RestRule(model, visible = 1e-4).judge(forces, state.velocity)
        // The step is solved to a small share of a vertex's weight, and the cloth is plainly not at rest.
        assertTrue(solved < 1e-3 * model.mass.min() * 9.81, "the step's leftover force is $solved N")
        assertFalse(rest.settled)
        // Every vertex carries its whole weight unbalanced: the single-vertex level alone is far over.
        assertTrue(rest.force > 100.0, "leftover force is ${rest.force} times the allowance")
        assertTrue(rest.speed > 10.0, "speed is ${rest.speed} times the allowance")
    }

    @Test
    fun aSheetHungByTwoCornersComesToRest() {
        val model = hanging()
        val solver = ClothSolver(model, Physics(dt = 1.0 / 30, dampingRate = 30.0), SolverSettings(iterations = 4), NewtonOptimizer())
        val state = ClothState(sheet.positions)
        val rule = RestRule(model, visible = 1e-4)
        val forces = DoubleArray(3 * model.vertexCount)
        var steps = 0
        var rest: Rest
        do {
            solver.step(state)
            solver.restForces(state, forces)
            rest = rule.judge(forces, state.velocity)
            steps++
        } while (!rest.settled && steps < 2000)
        println("hung sheet settled after $steps steps: force ${rest.force}, speed ${rest.speed}")
        assertTrue(rest.settled, "after $steps steps the leftover force is ${rest.force} and the speed ${rest.speed} times the allowance")
        // At rest means it stays: a hundred more steps move no vertex by the visible distance.
        val before = state.positions.copyOf()
        repeat(100) { solver.step(state) }
        val moved = (0 until model.vertexCount).maxOf { v ->
            sqrt(
                (0 until 3).sumOf {
                    (state.positions[3 * v + it] - before[3 * v + it]) * (state.positions[3 * v + it] - before[3 * v + it])
                },
            )
        }
        // The rule is an estimate: it promises about the visible distance, and is held here to twice it.
        assertTrue(moved < 2e-4, "a vertex moved $moved m after the rule said settled")
        println("after settling a vertex moved $moved m more")
    }

    @Test
    fun aRegionDriftingTogetherIsCaughtThoughNoVertexStandsOut() {
        val model = ClothModel.ofRestMesh(sheet.positions, sheet.faces)
        val rule = RestRule(model, visible = 1e-4)
        assertTrue(rule.levelCount in 3..8, "${rule.levelCount} levels of patches")
        val still = DoubleArray(3 * model.vertexCount)
        // Each vertex carries a fifth of its own allowance, all in one direction: over the whole sheet that adds up.
        val edge = 0.025
        val coherent = DoubleArray(3 * model.vertexCount)
        for (v in 0 until model.vertexCount) coherent[3 * v] = 0.2 * model.mass[v] * 9.81 * 1e-4 / edge
        val drifting = rule.judge(coherent, still)
        assertFalse(drifting.settled)
        assertTrue(drifting.force > 2.0, "a fifth of the allowance on each of 169 vertices is ${drifting.force} times the whole sheet's")
        // The same sizes in random directions cancel over a patch as fast as its allowance grows.
        val random = Random(5)
        val scattered = DoubleArray(3 * model.vertexCount) { if (random.nextBoolean()) coherent[it] else -coherent[it] }
        val rest = rule.judge(scattered, still)
        assertTrue(rest.settled, "scattered forces are ${rest.force} times the allowance")
    }
}
