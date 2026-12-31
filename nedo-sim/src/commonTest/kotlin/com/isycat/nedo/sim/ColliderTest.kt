package com.isycat.nedo.sim

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class ColliderTest {
    /** The corners of [count] boxes of 10 cm in a row along x, 5 cm apart, and their triangles, which face [out] of them or into them. */
    private fun boxes(count: Int, out: Boolean): Pair<DoubleArray, IntArray> {
        val quads = intArrayOf(0, 1, 3, 2, 4, 6, 7, 5, 0, 4, 5, 1, 2, 3, 7, 6, 0, 2, 6, 4, 1, 5, 7, 3)
        val positions = DoubleArray(24 * count) {
            val corner = it / 3 % 8
            (if (corner shr it % 3 and 1 == 0) 0.0 else 0.1) + (if (it % 3 == 0) 0.15 * (it / 24) else 0.0)
        }
        val faces = (0 until 6 * count).flatMap { quad ->
            val q = IntArray(4) { 8 * (quad / 6) + quads[4 * (quad % 6) + it] }
            if (out) listOf(q[0], q[2], q[1], q[0], q[3], q[2]) else listOf(q[0], q[1], q[2], q[0], q[2], q[3])
        }
        return positions to faces.toIntArray()
    }

    @Test
    fun everyVertexBelongsToThePartItIsConnectedTo() {
        val (positions, faces) = boxes(3, out = true)
        val collider = Collider(positions, faces)
        assertEquals(3, collider.parts)
        assertContentEquals(IntArray(24) { it / 8 }, collider.partOf)
    }

    @Test
    fun aClosedPartThatFacesInwardIsRefusedAndSaysWhy() {
        val (positions, faces) = boxes(2, out = false)
        val refused = assertFailsWith<IllegalArgumentException> { Collider(positions, faces) }
        assertTrue(refused.message.orEmpty().contains("inside out"), "it says: ${refused.message}")
    }

    @Test
    fun aPartWithAnOpenEdgeIsLetThroughWhicheverWayItFaces() {
        // A single triangle has no inside to tell.
        Collider(doubleArrayOf(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0), intArrayOf(0, 1, 2))
        Collider(doubleArrayOf(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0), intArrayOf(0, 2, 1))
    }

    /**
     * A closed band 20 cm thick that goes once around and [OVER] of a turn more while its radius grows by 15 cm, so that
     * its end lies partly inside its beginning, as an arm lies in a chest. Its outer side is at a radius of 1.1 m at first.
     */
    private fun fold(): Collider {
        val positions = DoubleArray(12 * (SLICES + 1)) {
            val slice = it / 12
            val corner = it / 3 % 4
            val angle = 2 * PI * (1 + OVER) * slice / SLICES
            val radius = 0.9 + 0.15 * slice / SLICES + if (corner == 1 || corner == 2) 0.2 else 0.0
            when (it % 3) {
                0 -> radius * cos(angle)
                1 -> radius * sin(angle)
                else -> if (corner < 2) -0.5 else 0.5
            }
        }
        val sides = (0 until 4 * SLICES).flatMap {
            val a = it / 4 * 4 + it % 4
            val b = it / 4 * 4 + (it + 1) % 4
            listOf(a, a + 4, b, b, a + 4, b + 4)
        }
        val end = 4 * SLICES
        val caps = listOf(0, 1, 2, 0, 2, 3, end, end + 2, end + 1, end, end + 3, end + 2)
        return Collider(positions, (sides + caps).toIntArray())
    }

    /** NeDO's rule, which counts the surfaces a ray crosses, takes this vertex for being inside and pulls it into the fold. */
    @Test
    fun clothWhereAPartPassesThroughItselfIsPushedOffTheSurfaceItLiesOn() {
        val collider = fold()
        assertEquals(1, collider.parts)
        val angle = 2 * PI * OVER / 2
        // Along this way out the beginning's outer side comes first, and the end's, 15 cm further out, lies around the vertex.
        val surface = 1.1 + 0.15 * (OVER / 2) / (1 + OVER)
        for (above in listOf(0.004, -0.004)) {
            val planes = BodyPlanes(1, 1)
            collider.planes(doubleArrayOf((surface + above) * cos(angle), (surface + above) * sin(angle), 0.1), planes, 0.02)
            val out = planes.normals[0] * cos(angle) + planes.normals[1] * sin(angle)
            assertTrue(out > 0.99, "$above m off the surface the plane faces $out of the way out")
        }
    }

    private companion object {
        const val OVER = 0.1
        const val SLICES = 440
    }
}
