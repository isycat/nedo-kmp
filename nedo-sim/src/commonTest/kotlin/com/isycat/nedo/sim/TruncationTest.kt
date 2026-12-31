package com.isycat.nedo.sim

import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class TruncationTest {
    private val radius = 0.02

    private class Scene(val mesh: CollisionMesh, val topology: Topology, val x: DoubleArray)

    private fun layers(columns: Int, gap: Double): Scene {
        val lower = Sheet(columns, columns, 0.01)
        val faces = lower.faces + IntArray(lower.faces.size) { lower.faces[it] + lower.vertexCount }
        val topology = Topology.of(2 * lower.vertexCount, faces)
        return Scene(CollisionMesh.of(topology), topology, lower.positions + Sheet(columns, columns, 0.01, gap).positions)
    }

    @Test
    fun randomMovesNeverMakeClothPassThroughCloth() {
        val scene = layers(columns = 6, gap = 0.004)
        val detector = ContactDetector(scene.mesh, ContactFilter.of(scene.topology, rings = 1))
        val truncation = Truncation(scene.mesh, radius)
        val intersections = Intersections(scene.mesh)
        val snapshot = ContactSnapshot(scene.mesh.vertexCount)
        val random = Random(42)
        val x = scene.x
        assertEquals(0, intersections.count(x))
        x.copyInto(snapshot.reference)
        detector.detect(x, radius, snapshot.pairs)
        var cutShort = 0
        repeat(400) { round ->
            // Moves of up to a centimetre in any direction, far more than the 4 mm between the sheets.
            val proposed = jittered(x, 0.01, random)
            val before = x.copyOf()
            val refresh = truncation.project(snapshot, x, proposed, x)
            if ((0 until x.size).any { abs(x[it] - proposed[it]) > 1e-12 }) cutShort++
            assertEquals(
                0,
                intersections.count(x),
                "round $round: edge ${intersections.firstEdge} meets triangle ${intersections.firstFace}",
            )
            for (v in 0 until scene.mesh.vertexCount) {
                val moved = sqrt((0 until 3).sumOf { (x[3 * v + it] - snapshot.reference[3 * v + it]).let { d -> d * d } })
                assertTrue(moved <= truncation.radius * (1 + 1e-9), "vertex $v left the region its contacts were searched in")
            }
            assertTrue((0 until x.size).any { x[it] != before[it] } || round > 0, "nothing moved at all")
            if (refresh) {
                x.copyInto(snapshot.reference)
                detector.detect(x, radius, snapshot.pairs)
            }
        }
        assertTrue(cutShort > 300, "the moves were meant to need cutting short, and $cutShort of 400 did")
    }

    @Test
    fun aMoveThatEndangersNothingIsMadeInFull() {
        val scene = layers(columns = 4, gap = 0.5)
        val truncation = Truncation(scene.mesh, radius)
        val snapshot = ContactSnapshot(scene.mesh.vertexCount)
        scene.x.copyInto(snapshot.reference)
        ContactDetector(scene.mesh, ContactFilter.of(scene.topology, rings = 2)).detect(scene.x, radius, snapshot.pairs)
        val proposed = jittered(scene.x, 0.004, Random(3))
        val out = DoubleArray(scene.x.size)
        val refresh = truncation.project(snapshot, scene.x, proposed, out)
        assertTrue(!refresh)
        for (i in out.indices) assertEquals(proposed[i], out[i], 1e-15)
    }

    @Test
    fun aVertexHeadingThroughATriangleStopsShortOfIt() {
        // One triangle in the plane y = 0 and one loose triangle above it whose corner dives 3 cm straight down.
        val x = doubleArrayOf(
            0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.1,
            0.03, 0.01, 0.03, 0.5, 0.3, 0.0, 0.5, 0.3, 0.1,
        )
        val topology = Topology.of(6, intArrayOf(0, 1, 2, 3, 4, 5))
        val mesh = CollisionMesh.of(topology)
        val truncation = Truncation(mesh, radius)
        val snapshot = ContactSnapshot(6)
        x.copyInto(snapshot.reference)
        ContactDetector(mesh, null).detect(x, radius, snapshot.pairs)
        assertTrue(snapshot.pairs.vertexFaceCount >= 1)
        val proposed = x.copyOf()
        proposed[10] = -0.02
        val out = DoubleArray(18)
        val refresh = truncation.project(snapshot, x, proposed, out)
        assertTrue(!refresh, "the vertex stayed inside the region its contacts were searched in")
        assertTrue(out[10] > 0.0 && out[10] < 0.01, "the vertex ended at height ${out[10]}")
        assertEquals(1, truncation.divided)
    }
}
