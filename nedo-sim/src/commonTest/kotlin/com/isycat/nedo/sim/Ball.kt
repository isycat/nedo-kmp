package com.isycat.nedo.sim

import kotlin.math.sqrt

/** A closed sphere of triangles: an icosahedron whose faces are each cut in four, [cuts] times over. */
internal class Ball(radius: Double, cuts: Int, centre: DoubleArray = DoubleArray(3)) {
    val positions: DoubleArray
    val faces: IntArray

    init {
        val t = (1.0 + sqrt(5.0)) / 2.0
        val points = arrayListOf(
            -1.0, t, 0.0, 1.0, t, 0.0, -1.0, -t, 0.0, 1.0, -t, 0.0, 0.0, -1.0, t, 0.0, 1.0, t,
            0.0, -1.0, -t, 0.0, 1.0, -t, t, 0.0, -1.0, t, 0.0, 1.0, -t, 0.0, -1.0, -t, 0.0, 1.0,
        )
        var triangles = intArrayOf(
            0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8,
            3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1,
        )
        repeat(cuts) {
            val middle = HashMap<Long, Int>()
            fun between(a: Int, b: Int): Int = middle.getOrPut(minOf(a, b).toLong() shl 32 or maxOf(a, b).toLong()) {
                for (axis in 0 until 3) points.add(0.5 * (points[3 * a + axis] + points[3 * b + axis]))
                points.size / 3 - 1
            }
            val finer = IntArray(4 * triangles.size)
            for (f in 0 until triangles.size / 3) {
                val a = triangles[3 * f]
                val b = triangles[3 * f + 1]
                val c = triangles[3 * f + 2]
                val ab = between(a, b)
                val bc = between(b, c)
                val ca = between(c, a)
                intArrayOf(a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca).copyInto(finer, 12 * f)
            }
            triangles = finer
        }
        positions = DoubleArray(points.size)
        for (v in 0 until points.size / 3) {
            val length = sqrt((0 until 3).sumOf { points[3 * v + it] * points[3 * v + it] })
            for (axis in 0 until 3) positions[3 * v + axis] = centre[axis] + radius * points[3 * v + axis] / length
        }
        faces = triangles
    }
}
