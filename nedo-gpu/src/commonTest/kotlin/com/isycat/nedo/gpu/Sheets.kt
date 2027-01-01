package com.isycat.nedo.gpu

import com.isycat.nedo.sim.Collider
import com.isycat.nedo.sim.Physics
import kotlin.coroutines.resume
import kotlin.coroutines.suspendCoroutine
import kotlin.math.sqrt
import kotlin.test.assertEquals

/** Small scenes that tests of contact share. */
internal object Sheets {
    /** How many vertices a side each of the two sheets of [layers] has. */
    const val LAYER = 6

    /** A box under the cloth, with its top at the height [top], m. */
    fun box(top: Double = 0.992): Collider {
        val quads = intArrayOf(0, 1, 3, 2, 4, 6, 7, 5, 0, 4, 5, 1, 2, 3, 7, 6, 0, 2, 6, 4, 1, 5, 7, 3)
        val positions = DoubleArray(24) {
            val corner = it / 3
            when (it % 3) {
                0 -> if (corner and 1 == 0) -0.01 else 0.05
                1 -> if (corner and 2 == 0) 0.95 else top
                else -> if (corner and 4 == 0) 0.02 else 0.1
            }
        }
        val faces = (0 until 6).flatMap { quad ->
            val q = IntArray(4) { quads[4 * quad + it] }
            listOf(q[0], q[2], q[1], q[0], q[3], q[2])
        }
        return Collider(positions, faces.toIntArray())
    }

    /** Two sheets of [LAYER] vertices a side unless [side] says otherwise, 1 cm apart, as one cloth: the second lies [gap] above the first, half a cell aside. */
    fun layers(gap: Double, side: Int = LAYER): Pair<DoubleArray, IntArray> {
        val each = side * side
        val positions = DoubleArray(6 * each) {
            val v = it / 3 % each
            val upper = it / 3 >= each
            when (it % 3) {
                0 -> 0.02 + 0.01 * (v % side) + (if (upper) 0.005 else 0.0)
                1 -> 1.0 + (if (upper) gap else 0.0)
                else -> 0.02 + 0.01 * (v / side) + (if (upper) 0.005 else 0.0)
            }
        }
        val faces = ArrayList<Int>()
        for (layer in 0 until 2) {
            for (row in 0 until side - 1) {
                for (column in 0 until side - 1) {
                    val v = layer * each + row * side + column
                    faces.addAll(listOf(v, v + 1, v + side, v + 1, v + side + 1, v + side))
                }
            }
        }
        return positions to faces.toIntArray()
    }

    /**
     * Two sheets lying on each other and on a box, each about as deep in contact as its weight presses it, and
     * hanging over the box's side: the sheets, their triangles and the height of the box's top.
     */
    fun resting(physics: Physics): Triple<DoubleArray, IntArray, Double> {
        // A vertex stands for a square centimetre of cloth. Contact pushes back with k d² / r at the depth d.
        val weight = 0.2 * 1e-4 * physics.gravity
        val depth = sqrt(weight * physics.clothContactRadius / physics.clothContactStiffness)
        val sheets = layers(physics.clothContactRadius - depth)
        return Triple(sheets.first, sheets.second, 1.0 - (physics.bodyContactRadius - depth))
    }
}

/** Takes one step, over again when a list had no room and was given it, and says what was searched and how often lists grew. */
internal suspend fun GpuSolver.take(gpu: Gpu, proposing: (GpuEncoder) -> Unit = {}): Pair<Searched, Int> {
    var grown = 0
    while (true) {
        val encoder = gpu.encoder()
        step(encoder) { proposing(encoder) }
        encoder.submit()
        val found = suspendCoroutine { waiting -> searched { waiting.resume(it) } }
        if (found.failure == null) return found to grown
        assertEquals(null, makeRoom(found, 1))
        grown++
    }
}
