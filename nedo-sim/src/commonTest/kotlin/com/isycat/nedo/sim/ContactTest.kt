package com.isycat.nedo.sim

import kotlin.math.sqrt
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class ContactTest {
    /** Two crumpled sheets, one above the other, as one mesh. */
    private class Layers(columns: Int, gap: Double, crumple: Double, seed: Int) {
        val lower = Sheet(columns, columns, 0.01)
        val vertexCount = 2 * lower.vertexCount
        val faces = lower.faces + IntArray(lower.faces.size) { lower.faces[it] + lower.vertexCount }
        val topology = Topology.of(vertexCount, faces)
        val mesh = CollisionMesh.of(topology)
        val x = jittered(lower.positions + Sheet(columns, columns, 0.01, gap).positions, crumple, Random(seed))
    }

    private fun distance(x: DoubleArray, closest: Closest, mesh: CollisionMesh, vertex: Int, face: Int): Double {
        closest.from(x, 3 * vertex).onTriangle(x, 3 * mesh.faces[3 * face], 3 * mesh.faces[3 * face + 1], 3 * mesh.faces[3 * face + 2])
        return sqrt((0 until 3).sumOf { (x[3 * vertex + it] - closest.out[it]) * (x[3 * vertex + it] - closest.out[it]) })
    }

    private fun edgeDistance(x: DoubleArray, closest: Closest, mesh: CollisionMesh, first: Int, second: Int): Double {
        val a = 3 * mesh.edges[2 * first]
        val b = 3 * mesh.edges[2 * first + 1]
        val c = 3 * mesh.edges[2 * second]
        val d = 3 * mesh.edges[2 * second + 1]
        closest.betweenEdges(x, a, b, c, d)
        return sqrt(
            (0 until 3).sumOf {
                val gap = x[a + it] + closest.s * (x[b + it] - x[a + it]) - x[c + it] - closest.t * (x[d + it] - x[c + it])
                gap * gap
            },
        )
    }

    @Test
    fun theDetectorFindsExactlyThePairsABruteSearchFinds() {
        val layers = Layers(columns = 8, gap = 0.006, crumple = 0.003, seed = 5)
        val mesh = layers.mesh
        val filter = ContactFilter.of(layers.topology, rings = 2)
        val radius = 0.012
        val pairs = ContactPairs()
        ContactDetector(mesh, filter).detect(layers.x, radius, pairs)
        val closest = Closest(1e-18)
        val expectedVertexFace = HashSet<Long>()
        for (v in 0 until mesh.vertexCount) {
            for (f in 0 until mesh.faceCount) {
                if (!filter.skipsVertexFace(v, f) &&
                    distance(layers.x, closest, mesh, v, f) < radius
                ) {
                    expectedVertexFace.add(v.toLong() shl 32 or f.toLong())
                }
            }
        }
        val expectedEdgeEdge = HashSet<Long>()
        for (a in 0 until mesh.edgeCount) {
            for (b in a + 1 until mesh.edgeCount) {
                if (!filter.skipsEdgeEdge(a, b) &&
                    edgeDistance(layers.x, closest, mesh, a, b) < radius
                ) {
                    expectedEdgeEdge.add(a.toLong() shl 32 or b.toLong())
                }
            }
        }
        val foundVertexFace = (0 until pairs.vertexFaceCount).map { pairs.vertex[it].toLong() shl 32 or pairs.face[it].toLong() }
        val foundEdgeEdge = (0 until pairs.edgeEdgeCount).map { pairs.firstEdge[it].toLong() shl 32 or pairs.secondEdge[it].toLong() }
        assertTrue(expectedVertexFace.size > 1000 && expectedEdgeEdge.size > 1000, "the scene is meant to be full of contacts")
        assertEquals(foundVertexFace.size, foundVertexFace.toSet().size, "a vertex and triangle were listed twice")
        assertEquals(foundEdgeEdge.size, foundEdgeEdge.toSet().size, "two edges were listed twice")
        assertEquals(expectedVertexFace, foundVertexFace.toSet())
        assertEquals(expectedEdgeEdge, foundEdgeEdge.toSet())
    }

    @Test
    fun theSearchMeasuresANumberOfCandidatesInProportionToWhatItFinds() {
        // Four times the cloth must cost about four times the work, and never the square of it.
        val work = listOf(10, 20).map { columns ->
            val layers = Layers(columns, gap = 0.006, crumple = 0.002, seed = 9)
            val detector = ContactDetector(layers.mesh, ContactFilter.of(layers.topology, rings = 2))
            val pairs = ContactPairs()
            detector.detect(layers.x, 0.012, pairs)
            detector.measured.toDouble() / (pairs.vertexFaceCount + pairs.edgeEdgeCount)
        }
        assertTrue(work[0] < 6.0 && work[1] < 6.0, "candidates measured per pair found: $work")
    }

    @Test
    fun neighboursInTheMeshAreNotContacts() {
        val sheet = Sheet(4, 4, 0.01)
        val topology = Topology.of(sheet.vertexCount, sheet.faces)
        val filter = ContactFilter.of(topology, rings = 2)
        val centre = sheet.index(2, 2)
        for (f in 0 until topology.faceCount) {
            val corners = (0 until 3).map { topology.faces[3 * f + it] }
            val touchesNeighbour = corners.any { it == centre || model(topology).contains(centre, it) }
            assertEquals(touchesNeighbour, filter.skipsVertexFace(centre, f), "triangle $f with corners $corners")
        }
    }

    private fun model(topology: Topology): IntRows = IntRows.neighbours(topology.vertexCount, topology.edges)

    @Test
    fun aSeamThatIsStitchedCountsAsOnePieceOfCloth() {
        // Two separate strips, stitched along the edge where they face each other.
        val strip = Sheet(4, 1, 0.01)
        val count = strip.vertexCount
        val faces = strip.faces + IntArray(strip.faces.size) { strip.faces[it] + count }
        val topology = Topology.of(2 * count, faces)
        val seam = (0..4).flatMap { listOf(strip.index(it, 1), count + strip.index(it, 0), count + strip.index(it, 0)) }.toIntArray()
        val stitched = ContactFilter.of(topology, rings = 2, Stitches(seam, DoubleArray(5), 1.0))
        val apart = ContactFilter.of(topology, rings = 2)
        val vertex = strip.index(2, 1)
        val faceAcross = (0 until topology.faceCount).first { f ->
            (0 until 3).any { topology.faces[3 * f + it] == count + strip.index(2, 0) } &&
                f >= strip.faces.size / 3
        }
        assertFalse(apart.skipsVertexFace(vertex, faceAcross))
        assertTrue(stitched.skipsVertexFace(vertex, faceAcross))
    }
}
