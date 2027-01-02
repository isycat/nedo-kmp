package com.isycat.nedo.sim

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class CoarseLevelTest {
    private val side = 12

    /** Two sheets that are not connected. */
    private val graph: IntRows = run {
        val rest = DoubleArray(2 * 3 * side * side) {
            val v = it / 3
            0.01 * if (it % 3 == 0) {
                v % side
            } else if (it % 3 == 1) {
                v / side % side
            } else {
                5 * (v / (side * side))
            }
        }
        val faces = (0 until 2 * side * (side - 1)).filter { it % side < side - 1 }.flatMap { at ->
            val v = if (at < side * (side - 1)) at else at + side
            listOf(v, v + 1, v + side, v + 1, v + side + 1, v + side)
        }
        ClothModel.ofRestMesh(rest, faces.toIntArray()).graph
    }
    private val level = CoarseLevel(graph)

    private fun middlesOf(v: Int) = (CoarseLevel.MOST * v until CoarseLevel.MOST * (v + 1)).filter {
        level.weights[it] > 0
    }.map { level.from[it] }

    @Test
    fun everyVertexGoesWithMiddlesNextToItAndNoOthers() {
        val cloth = graph.rowCount
        val middle = (0 until cloth).filter { v -> middlesOf(v).let { it.size == 1 && level.weights[CoarseLevel.MOST * v] == 1.0 } }
        assertTrue(middle.size >= level.count)
        for (v in 0 until cloth) {
            assertEquals(1.0, (0 until CoarseLevel.MOST).sumOf { level.weights[CoarseLevel.MOST * v + it] }, 1e-12)
            assertTrue(middlesOf(v).distinct().size == middlesOf(v).size)
        }
        assertEquals((0 until level.count).toSet(), (0 until cloth).flatMap(::middlesOf).toSet())
        assertTrue(level.count in cloth / 7..cloth / 3, "${level.count} middles for $cloth vertices")
    }

    @Test
    fun middlesHearThemselvesAndEachOther() {
        for (a in 0 until level.count) {
            assertTrue(level.neighbours.contains(a, a))
            val heard = (level.neighbours.start[a] until level.neighbours.start[a + 1]).map { level.neighbours.items[it] }
            assertTrue(heard.all { level.neighbours.contains(it, a) })
        }
    }

    @Test
    fun piecesThatAreNotConnectedStayApart() {
        val half = graph.rowCount / 2
        val first = (0 until half).flatMap(::middlesOf).toSet()
        assertTrue((half until graph.rowCount).flatMap(::middlesOf).none { it in first })
    }
}
