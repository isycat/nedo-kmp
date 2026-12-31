package com.isycat.nedo.sim

import kotlin.random.Random

/** A flat rectangle of cloth in the x-z plane, with [columns] by [rows] squares, each cut in two triangles. */
internal class Sheet(val columns: Int, val rows: Int, val size: Double, height: Double = 0.0) {
    val vertexCount = (columns + 1) * (rows + 1)
    val positions = DoubleArray(3 * vertexCount)
    val faces = IntArray(6 * columns * rows)

    init {
        for (r in 0..rows) {
            for (c in 0..columns) {
                val v = 3 * index(c, r)
                positions[v] = size * c
                positions[v + 1] = height
                positions[v + 2] = size * r
            }
        }
        var f = 0
        for (r in 0 until rows) {
            for (c in 0 until columns) {
                val a = index(c, r)
                val b = index(c + 1, r)
                val d = index(c, r + 1)
                val e = index(c + 1, r + 1)
                // Alternating diagonals, so that the mesh has no preferred direction.
                val corners = if ((r + c) % 2 == 0) intArrayOf(a, d, b, b, d, e) else intArrayOf(a, d, e, a, e, b)
                corners.copyInto(faces, f)
                f += 6
            }
        }
    }

    fun index(column: Int, row: Int): Int = row * (columns + 1) + column
}

/** [positions] with every coordinate moved by up to [amount] either way. */
internal fun jittered(positions: DoubleArray, amount: Double, random: Random): DoubleArray =
    DoubleArray(positions.size) { positions[it] + amount * (2.0 * random.nextDouble() - 1.0) }
