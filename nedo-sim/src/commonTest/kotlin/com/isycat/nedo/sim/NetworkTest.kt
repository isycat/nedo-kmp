package com.isycat.nedo.sim

import com.isycat.nedo.sim.generated.NetworkParityFixture
import com.isycat.nedo.weights.PublishedWeights
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Checks the network against numbers the NeDO authors' own PyTorch network produced from the same weights
 * (third-party/nedo-web-sim/tests/fixtures/gnn-parity.json, made by that project's `generate-parity-fixtures.py`).
 */
class NetworkTest {
    private val weights = PublishedWeights.load()

    @Test
    fun thePublishedWeightsHoldTheNetworkThePaperDescribes() {
        assertEquals(113_574, weights.parameterCount)
        assertEquals(96, weights.width)
        assertEquals(1, weights.depth)
        assertEquals(1e-4, weights.initialScale, 1e-12)
    }

    @Test
    fun theErrorFunctionMatchesKnownValues() {
        // Values of erfc from Abramowitz and Stegun, table 7.1.
        assertEquals(1.0, LearnedOptimizer.erfc(0.0), 1e-15)
        assertEquals(0.4795001221869535, LearnedOptimizer.erfc(0.5), 1e-14)
        assertEquals(0.15729920705028513, LearnedOptimizer.erfc(1.0), 1e-14)
        assertEquals(0.004677734981047266, LearnedOptimizer.erfc(2.0), 1e-15)
        assertEquals(2.209049699858544e-05, LearnedOptimizer.erfc(3.0), 1e-18)
        assertEquals(1.5374597944280347e-12, LearnedOptimizer.erfc(5.0), 1e-24)
        assertEquals(2.0 - 0.15729920705028513, LearnedOptimizer.erfc(-1.0), 1e-14)
    }

    @Test
    fun everyIterationOfEveryReferenceCaseIsReproduced() {
        val worst = items(field(NetworkParityFixture.value, "cases")).maxOf { furthestFromReference(it) }
        // The reference ran in 32-bit floats and this network in 64-bit, so they agree to 32-bit rounding.
        assertTrue(worst < 2e-5, "the network is $worst away from the reference")
        println("network parity: features, direction, scale and step within $worst")
    }

    /** Runs one case of the fixture and returns the largest difference from its numbers, steps measured by their scale. */
    private fun furthestFromReference(case: Any?): Double {
        val optimizer = LearnedOptimizer(weights)
        val pinned = items(field(case, "pinned")).map { it as Boolean }.toBooleanArray()
        val count = pinned.size
        val edges = items(field(case, "undirected_edges")).map { it as DoubleArray }
        val graph = IntRows.neighbours(count, IntArray(2 * edges.size) { edges[it / 2][it % 2].toInt() })
        val history = History(count, optimizer.initialScale)
        val update = DoubleArray(3 * count)
        val features = DoubleArray(9 * count)
        var worst = 0.0
        for (iteration in items(field(case, "iterations"))) {
            val expected = field(iteration, "expected")
            optimizer.propose(rows(field(iteration, "gradient")), history, pinned, graph, update, features)
            val scale = DoubleArray(update.size) { exp(history.logScale[it % 3]) }
            val wanted = rows(field(expected, "update"))
            worst = max(worst, distance(rows(field(expected, "features")), features))
            worst = max(worst, distance(field(expected, "log_scale") as DoubleArray, history.logScale))
            worst = max(worst, distance(rows(field(expected, "direction")), DoubleArray(update.size) { update[it] / scale[it] }))
            worst = max(worst, update.indices.maxOf { abs(wanted[it] - update[it]) / scale[it] })
            // The fixture halves one vertex's step as truncation would, to check that the next iteration reads it.
            val accepted = field(iteration, "accepted_scale_v4") as? Double ?: 1.0
            if (accepted != 1.0) for (axis in 0 until 3) history.lastUpdate[12 + axis] *= accepted
        }
        return worst
    }

    private fun field(value: Any?, name: String): Any? = (value as Map<*, *>)[name]

    private fun items(value: Any?): List<Any?> = value as List<*>

    private fun rows(value: Any?): DoubleArray = items(value).flatMap { (it as DoubleArray).asList() }.toDoubleArray()

    private fun distance(a: DoubleArray, b: DoubleArray): Double {
        assertEquals(a.size, b.size)
        return a.indices.maxOf { abs(a[it] - b[it]) }
    }
}
