package com.isycat.nedo.sim

import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class IntersectionsTest {
    @Test
    fun aFlatSheetDoesNotMeetItself() {
        // Every edge lies in the plane of every triangle, the case a rounded test gets wrong.
        val sheet = Sheet(6, 6, 0.01)
        val mesh = CollisionMesh.of(Topology.of(sheet.vertexCount, sheet.faces))
        assertEquals(0, Intersections(mesh).count(sheet.positions))
    }

    @Test
    fun aSheetFoldedThroughItselfIsCaught() {
        val sheet = Sheet(6, 6, 0.01)
        val mesh = CollisionMesh.of(Topology.of(sheet.vertexCount, sheet.faces))
        val x = sheet.positions.copyOf()
        // One corner is pulled across the sheet and pushed down through it.
        val corner = 3 * sheet.index(0, 0)
        x[corner] = 0.034
        x[corner + 1] = -0.01
        x[corner + 2] = 0.037
        for (neighbour in listOf(sheet.index(1, 0), sheet.index(0, 1))) x[3 * neighbour + 1] = 0.01
        val intersections = Intersections(mesh)
        assertTrue(intersections.count(x) > 0)
        assertTrue(intersections.firstEdge >= 0 && intersections.firstFace >= 0)
    }

    @Test
    fun aSegmentThroughATriangleMeetsItAndOnePastItDoesNot() {
        val x = doubleArrayOf(
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
            0.2, 0.2, -1.0, 0.2, 0.2, 1.0,
            0.9, 0.9, -1.0, 0.9, 0.9, 1.0,
            0.2, 0.2, 0.5, 0.2, 0.2, 1.0,
            0.5, 0.5, -1.0, 0.5, 0.5, 1.0,
            -1.0, 0.3, 0.0, 2.0, 0.3, 0.0,
            -1.0, -0.3, 0.0, 2.0, -0.3, 0.0,
        )
        val intersections = Intersections(CollisionMesh.of(Topology.of(3, intArrayOf(0, 1, 2))))
        assertTrue(intersections.meets(x, 9, 12, 0, 3, 6), "through the middle")
        assertTrue(!intersections.meets(x, 15, 18, 0, 3, 6), "past the long side")
        assertTrue(!intersections.meets(x, 21, 24, 0, 3, 6), "stopping above")
        assertTrue(intersections.meets(x, 27, 30, 0, 3, 6), "exactly through the long side")
        assertTrue(intersections.meets(x, 33, 36, 0, 3, 6), "lying in the plane, across the triangle")
        assertTrue(!intersections.meets(x, 39, 42, 0, 3, 6), "lying in the plane, beside the triangle")
    }

    @Test
    fun theCheckAgreesWithABruteSearchOnCrumpledCloth() {
        val sheet = Sheet(7, 7, 0.01)
        val mesh = CollisionMesh.of(Topology.of(sheet.vertexCount, sheet.faces))
        val intersections = Intersections(mesh)
        val random = Random(8)
        repeat(20) {
            val x = jittered(sheet.positions, 0.012, random)
            var expected = 0
            for (e in 0 until mesh.edgeCount) {
                for (f in 0 until mesh.faceCount) {
                    val ends = setOf(mesh.edges[2 * e], mesh.edges[2 * e + 1])
                    if ((0 until 3).any { mesh.faces[3 * f + it] in ends }) continue
                    val corners = (0 until 3).map { 3 * mesh.faces[3 * f + it] }
                    if (intersections.meets(
                            x,
                            3 * mesh.edges[2 * e],
                            3 * mesh.edges[2 * e + 1],
                            corners[0],
                            corners[1],
                            corners[2],
                        )
                    ) {
                        expected++
                    }
                }
            }
            assertTrue(expected > 0, "the cloth is meant to be crumpled through itself")
            assertEquals(expected, intersections.count(x))
        }
    }
}
