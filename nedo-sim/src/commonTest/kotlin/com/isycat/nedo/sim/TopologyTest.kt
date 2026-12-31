package com.isycat.nedo.sim

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class TopologyTest {
    @Test
    fun aSheetHasTheEdgesAndHingesEulerPredicts() {
        val sheet = Sheet(columns = 7, rows = 5, size = 0.1)
        val topology = Topology.of(sheet.vertexCount, sheet.faces)
        assertEquals(70, topology.faceCount)
        // A disc: vertices - edges + faces = 1.
        assertEquals(sheet.vertexCount + topology.faceCount - 1, topology.edgeCount)
        val boundary = 2 * (7 + 5)
        assertEquals(topology.edgeCount - boundary, topology.hingeCount)
    }

    @Test
    fun everyHingeNamesTwoTrianglesAcrossItsEdge() {
        val sheet = Sheet(columns = 4, rows = 3, size = 0.1)
        val topology = Topology.of(sheet.vertexCount, sheet.faces)
        val triangles = (0 until topology.faceCount).map { f -> (0 until 3).map { topology.faces[3 * f + it] }.toSet() }.toSet()
        for (h in 0 until topology.hingeCount) {
            val start = topology.hinges[4 * h + 2]
            val finish = topology.hinges[4 * h + 3]
            assertTrue(setOf(topology.hinges[4 * h], start, finish) in triangles)
            assertTrue(setOf(topology.hinges[4 * h + 1], start, finish) in triangles)
            val e = topology.hingeEdge[h]
            assertEquals(setOf(start, finish), setOf(topology.edges[2 * e], topology.edges[2 * e + 1]))
        }
    }

    @Test
    fun anEdgeSharedByThreeTrianglesIsRefused() {
        val faces = intArrayOf(0, 1, 2, 0, 1, 3, 0, 1, 4)
        assertFailsWith<IllegalArgumentException> { Topology.of(5, faces) }
    }

    @Test
    fun theGraphListsEachVertexWithItsNeighbours() {
        val sheet = Sheet(columns = 2, rows = 2, size = 0.1)
        val model = ClothModel.ofRestMesh(sheet.positions, sheet.faces)
        val graph = model.graph
        for (v in 0 until model.vertexCount) assertTrue(graph.contains(v, v))
        for (e in 0 until model.topology.edgeCount) {
            val a = model.topology.edges[2 * e]
            val b = model.topology.edges[2 * e + 1]
            assertTrue(graph.contains(a, b) && graph.contains(b, a))
        }
        assertEquals(2 * model.topology.edgeCount + model.vertexCount, graph.items.size)
    }
}
