package com.isycat.nedo.sim

import kotlin.math.abs
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class MeshOrderTest {
    private val side = 20

    /** A square sheet whose vertices are numbered at random. */
    private val number = (0 until side * side).shuffled(Random(3)).toIntArray()
    private val rest = DoubleArray(3 * side * side).also {
        for (v in number.indices) {
            it[3 * number[v]] = (v / side).toDouble()
            it[3 * number[v] + 1] = (v % side).toDouble()
        }
    }
    private val faces = (0 until side - 1).flatMap { i ->
        (0 until side - 1).flatMap { j ->
            val a = i * side + j
            listOf(a, a + side, a + 1, a + 1, a + side, a + side + 1).map { number[it] }
        }
    }.toIntArray()

    @Test
    fun theMeshIsTheSameMesh() {
        val order = MeshOrder.of(rest, faces)
        assertContentEquals(rest, order.restore(order.arrange(rest)))
        val before = faces.toList().chunked(3).toSet()
        val after = order.faces.map { order.vertices[it] }.chunked(3).toSet()
        assertEquals(before, after)
    }

    @Test
    fun neighboursComeNearEachOther() {
        val order = MeshOrder.of(rest, faces)
        assertTrue(apart(order.faces) < apart(faces) / 10, "half the edges span ${apart(order.faces)}, before ${apart(faces)}")
    }

    /** How far apart in memory the ends of the middle edge are. */
    private fun apart(faces: IntArray): Int {
        val spans = Topology.of(side * side, faces).edges.toList().chunked(2).map { (a, b) -> abs(a - b) }
        return spans.sorted()[spans.size / 2]
    }
}
