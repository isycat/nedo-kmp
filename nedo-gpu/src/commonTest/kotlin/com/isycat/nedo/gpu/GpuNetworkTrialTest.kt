package com.isycat.nedo.gpu

import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.weights.PublishedWeights
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.milliseconds

class GpuNetworkTrialTest {
    @Test
    fun anotherWayOfWorkingTheNetworkHasToBeClearlyFasterToBeUsed() {
        val kinds = listOf(Shares(32, 3, 4, staged = true), Shares(32, 3, 8), Shares(16, 3, 4))
        assertEquals(kinds[0], NetworkTrial.chosen(kinds, listOf(100.milliseconds, 95.milliseconds, 120.milliseconds)))
        assertEquals(kinds[1], NetworkTrial.chosen(kinds, listOf(100.milliseconds, 60.milliseconds, 70.milliseconds)))
    }

    @Test
    fun theWaysOfWorkingTheNetworkAreTriedOnTheCloth(): GpuTestResult = gpuTest { gpu ->
        val rest = DoubleArray(3 * TRIED * TRIED) {
            when (it % 3) {
                0 -> 0.01 * (it / 3 % TRIED)
                1 -> 0.01 * (it / 3 / TRIED)
                else -> 0.0
            }
        }
        val faces = IntArray(6 * (TRIED - 1) * (TRIED - 1)) {
            val square = it / 6
            square / (TRIED - 1) * TRIED + square % (TRIED - 1) + intArrayOf(0, 1, TRIED, TRIED, 1, TRIED + 1)[it % 6]
        }
        val kinds = listOf(Shares(8, blocks = 3, vertices = 2), Shares(8, blocks = 3, vertices = 1, staged = true))
        val chosen = NetworkTrial(gpu, PublishedWeights.load(), ClothModel.ofRestMesh(rest, faces)).fastest(kinds)
        assertTrue(chosen in kinds)
    }

    private companion object {
        /** Vertices along each side of the cloth. */
        const val TRIED = 20
    }
}
