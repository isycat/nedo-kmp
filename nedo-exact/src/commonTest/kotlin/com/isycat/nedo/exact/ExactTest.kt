package com.isycat.nedo.exact

import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class ExactTest {
    /** Whole-number coordinates small enough that 64-bit integers hold the determinant exactly. */
    private fun point(random: Random): LongArray = LongArray(3) { random.nextLong(-100_000, 100_000) }

    private fun determinant(a: LongArray, b: LongArray, c: LongArray, d: LongArray): Long {
        val p = LongArray(3) { a[it] - d[it] }
        val q = LongArray(3) { b[it] - d[it] }
        val r = LongArray(3) { c[it] - d[it] }
        return p[2] * (q[0] * r[1] - q[1] * r[0]) + q[2] * (r[0] * p[1] - r[1] * p[0]) + r[2] * (p[0] * q[1] - p[1] * q[0])
    }

    @Test
    fun theSideOfAPlaneIsRightEvenWhenThePointIsAlmostOnIt() {
        val random = Random(1)
        val exact = Exact()
        // Scaled by a power of two and moved far from the origin, where rounding swamps a naive determinant.
        val scale = 1.0 / (1L shl 30)
        repeat(2000) { round ->
            val a = point(random)
            val b = point(random)
            val c = point(random)
            // d on the plane through a, b, c, then moved off it by nothing, or by one unit along one axis.
            val i = random.nextLong(-3, 4)
            val j = random.nextLong(-3, 4)
            val d = LongArray(3) { a[it] + i * (b[it] - a[it]) + j * (c[it] - a[it]) }
            d[round % 3] += random.nextLong(-1, 2)
            val shift = 1L shl 22
            val x = DoubleArray(12)
            listOf(a, b, c, d).forEachIndexed { n, point -> for (axis in 0 until 3) x[3 * n + axis] = (point[axis] + shift) * scale }
            val expected = determinant(a, b, c, d)
            assertEquals(
                if (expected > 0) {
                    1
                } else if (expected < 0) {
                    -1
                } else {
                    0
                },
                exact.side(x, 0, 3, 6, 9),
                "round $round",
            )
        }
        assertTrue(exact.exactAnswers > 300, "the test is meant to need the exact sum, and needed it ${exact.exactAnswers} times")
    }

    @Test
    fun theSideOfALineIsRightEvenWhenThePointIsAlmostOnIt() {
        val random = Random(2)
        val exact = Exact()
        val scale = 1.0 / (1L shl 30)
        repeat(2000) { round ->
            val a = point(random)
            val b = point(random)
            val along = random.nextLong(-3, 4)
            val c = LongArray(3) { a[it] + along * (b[it] - a[it]) }
            c[round % 2] += random.nextLong(-1, 2)
            val x = DoubleArray(9)
            listOf(a, b, c).forEachIndexed { n, point -> for (axis in 0 until 3) x[3 * n + axis] = (point[axis] + (1L shl 22)) * scale }
            val expected = (a[0] - c[0]) * (b[1] - c[1]) - (a[1] - c[1]) * (b[0] - c[0])
            assertEquals(
                if (expected > 0) {
                    1
                } else if (expected < 0) {
                    -1
                } else {
                    0
                },
                exact.side2(x, 0, 3, 6, 0, 1),
                "round $round",
            )
        }
        assertTrue(exact.exactAnswers > 300, "the test is meant to need the exact sum, and needed it ${exact.exactAnswers} times")
    }

    @Test
    fun aPointAlmostOnACircleIsPlacedOnTheRightSideOfIt() {
        val random = Random(3)
        val exact = Exact()
        val scale = 1.0 / (1L shl 20)
        var onCircle = 0
        repeat(2000) { round ->
            // Four points of a whole-number circle x² + y² = r², found from Pythagorean pairs, in anticlockwise order.
            val m = random.nextLong(2, 40)
            val n = random.nextLong(1, m)
            val p = m * m - n * n
            val q = 2 * m * n
            val points = listOf(longArrayOf(p, q), longArrayOf(-q, p), longArrayOf(-p, -q), longArrayOf(q, -p))
            val d = points[3].copyOf()
            d[round % 2] += random.nextLong(-1, 2)
            val centre = longArrayOf(random.nextLong(-1000, 1000), random.nextLong(-1000, 1000))
            val x = DoubleArray(8)
            (points.take(3) + listOf(d)).forEachIndexed { i, point ->
                for (axis in 0 until 2) x[2 * i + axis] = (point[axis] + centre[axis] + (1L shl 12)) * scale
            }
            val radius = p * p + q * q
            val inside = radius - (d[0] * d[0] + d[1] * d[1])
            if (inside == 0L) onCircle++
            assertEquals(
                if (inside > 0) {
                    1
                } else if (inside < 0) {
                    -1
                } else {
                    0
                },
                exact.inCircle(x, 0, 2, 4, 6),
                "round $round",
            )
        }
        assertTrue(onCircle > 300 && exact.exactAnswers > 300, "the test is meant to need the exact sum")
    }
}
