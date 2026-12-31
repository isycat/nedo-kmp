package com.isycat.nedo.exact

import kotlin.math.abs

/**
 * Signs of determinants of 64-bit coordinates, computed without rounding error: which side of a plane a point lies on,
 * and which side of a line. A quick estimate answers when its error bound allows, and otherwise the determinant is
 * summed exactly as a list of floats that do not overlap (Shewchuk, "Adaptive Precision Floating-Point Arithmetic and
 * Fast Robust Geometric Predicates", 1997).
 *
 * One instance serves one thread.
 */
public class Exact {
    private var sum = DoubleArray(128)
    private var size = 0

    /** How many answers needed the exact sum, for tests. */
    public var exactAnswers: Long = 0L
        private set

    /**
     * The side of the plane through a, b, c that d lies on, as -1, 0 or 1. The points are offsets into [x].
     * Zero means exactly on the plane.
     */
    public fun side(x: DoubleArray, a: Int, b: Int, c: Int, d: Int): Int {
        val adx = x[a] - x[d]
        val ady = x[a + 1] - x[d + 1]
        val adz = x[a + 2] - x[d + 2]
        val bdx = x[b] - x[d]
        val bdy = x[b + 1] - x[d + 1]
        val bdz = x[b + 2] - x[d + 2]
        val cdx = x[c] - x[d]
        val cdy = x[c + 1] - x[d + 1]
        val cdz = x[c + 2] - x[d + 2]
        val estimate = adz * (bdx * cdy - bdy * cdx) + bdz * (cdx * ady - cdy * adx) + cdz * (adx * bdy - ady * bdx)
        val size = (abs(bdx * cdy) + abs(bdy * cdx)) * abs(adz) + (abs(cdx * ady) + abs(cdy * adx)) * abs(bdz) +
            (abs(adx * bdy) + abs(ady * bdx)) * abs(cdz)
        if (abs(estimate) > PLANE_BOUND * size) return if (estimate > 0.0) 1 else -1
        // The same determinant from the coordinates themselves, with no subtraction that could round:
        // | a 1 |
        // | b 1 |  =  -minor(b, c, d) + minor(a, c, d) - minor(a, b, d) + minor(a, b, c)
        // | c 1 |
        // | d 1 |
        // which has the sign of the estimate above with its rows in the order (a - d, b - d, c - d).
        exactAnswers++
        this.size = 0
        minor(x, b, c, d, -1.0)
        minor(x, a, c, d, 1.0)
        minor(x, a, b, d, -1.0)
        minor(x, a, b, c, 1.0)
        return sign()
    }

    /** The side of the line through a and b that c lies on, in the two coordinates [u] and [v] of each point. */
    public fun side2(x: DoubleArray, a: Int, b: Int, c: Int, u: Int, v: Int): Int {
        val left = (x[a + u] - x[c + u]) * (x[b + v] - x[c + v])
        val right = (x[a + v] - x[c + v]) * (x[b + u] - x[c + u])
        val estimate = left - right
        if (abs(estimate) > LINE_BOUND * (abs(left) + abs(right))) return if (estimate > 0.0) 1 else -1
        exactAnswers++
        size = 0
        product(x[a + u], x[b + v], 1.0, 1.0)
        product(x[a + u], x[c + v], 1.0, -1.0)
        product(x[c + u], x[b + v], 1.0, -1.0)
        product(x[a + v], x[b + u], 1.0, -1.0)
        product(x[a + v], x[c + u], 1.0, 1.0)
        product(x[c + v], x[b + u], 1.0, 1.0)
        return sign()
    }

    /**
     * Whether the point d lies inside the circle through a, b and c, as 1, on it as 0, or outside as -1, for a, b, c
     * in anticlockwise order. The points are offsets into [x], two coordinates each.
     */
    public fun inCircle(x: DoubleArray, a: Int, b: Int, c: Int, d: Int): Int {
        val adx = x[a] - x[d]
        val ady = x[a + 1] - x[d + 1]
        val bdx = x[b] - x[d]
        val bdy = x[b + 1] - x[d + 1]
        val cdx = x[c] - x[d]
        val cdy = x[c + 1] - x[d + 1]
        val aLift = adx * adx + ady * ady
        val bLift = bdx * bdx + bdy * bdy
        val cLift = cdx * cdx + cdy * cdy
        val estimate = aLift * (bdx * cdy - cdx * bdy) + bLift * (cdx * ady - adx * cdy) + cLift * (adx * bdy - bdx * ady)
        val size = (abs(bdx * cdy) + abs(cdx * bdy)) * aLift + (abs(cdx * ady) + abs(adx * cdy)) * bLift +
            (abs(adx * bdy) + abs(bdx * ady)) * cLift
        if (abs(estimate) > CIRCLE_BOUND * size) return if (estimate > 0.0) 1 else -1
        // The same determinant from the coordinates themselves, expanded along its column of squared lengths.
        exactAnswers++
        this.size = 0
        lifted(x, a, b, c, d, 1.0)
        lifted(x, b, a, c, d, -1.0)
        lifted(x, c, a, b, d, 1.0)
        lifted(x, d, a, b, c, -1.0)
        return sign()
    }

    /** Adds [sign] times the squared length of the point p times the signed area of the triangle q, r, s. */
    private fun lifted(x: DoubleArray, p: Int, q: Int, r: Int, s: Int, sign: Double) {
        for (axis in 0 until 2) {
            val square = x[p + axis]
            product4(square, x[q], x[r + 1], sign)
            product4(square, x[q], x[s + 1], -sign)
            product4(square, x[q + 1], x[r], -sign)
            product4(square, x[q + 1], x[s], sign)
            product4(square, x[r], x[s + 1], sign)
            product4(square, x[r + 1], x[s], -sign)
        }
    }

    /** Adds `sign * a * a * b * c` to the sum, exactly. */
    private fun product4(a: Double, b: Double, c: Double, sign: Double) {
        val square = a * a
        val squareLow = tail(a, a, square)
        val other = b * c
        val otherLow = tail(b, c, other)
        pair(square, other, sign)
        pair(square, otherLow, sign)
        pair(squareLow, other, sign)
        pair(squareLow, otherLow, sign)
    }

    /** Adds `sign * a * b` to the sum, exactly. */
    private fun pair(a: Double, b: Double, sign: Double) {
        val high = a * b
        add(sign * tail(a, b, high))
        add(sign * high)
    }

    /** Adds [sign] times the determinant of the 3x3 matrix whose rows are the points p, q, r. */
    private fun minor(x: DoubleArray, p: Int, q: Int, r: Int, sign: Double) {
        product(x[p], x[q + 1], x[r + 2], sign)
        product(x[p], x[q + 2], x[r + 1], -sign)
        product(x[p + 1], x[q + 2], x[r], sign)
        product(x[p + 1], x[q], x[r + 2], -sign)
        product(x[p + 2], x[q], x[r + 1], sign)
        product(x[p + 2], x[q + 1], x[r], -sign)
    }

    /** Adds `sign * a * b * c` to the sum, exactly. */
    private fun product(a: Double, b: Double, c: Double, sign: Double) {
        val high = a * b
        val low = tail(a, b, high)
        val highC = high * c
        add(sign * tail(low, c, low * c))
        add(sign * low * c)
        add(sign * tail(high, c, highC))
        add(sign * highC)
    }

    /** The rounding error of the product [a] times [b], whose rounded value is [product] (Dekker's product). */
    private fun tail(a: Double, b: Double, product: Double): Double {
        val splitA = SPLITTER * a
        val highA = splitA - (splitA - a)
        val lowA = a - highA
        val splitB = SPLITTER * b
        val highB = splitB - (splitB - b)
        val lowB = b - highB
        return lowA * lowB - (((product - highA * highB) - lowA * highB) - highA * lowB)
    }

    /** Adds one float to the sum, keeping its parts from overlapping (Shewchuk's Grow-Expansion). */
    private fun add(value: Double) {
        if (size == sum.size) sum = sum.copyOf(2 * size)
        var carry = value
        for (i in 0 until size) {
            val part = sum[i]
            val total = carry + part
            val virtual = total - carry
            sum[i] = (carry - (total - virtual)) + (part - virtual)
            carry = total
        }
        sum[size++] = carry
    }

    /** The sign of the sum: that of its most significant part that is not zero. */
    private fun sign(): Int {
        var top = size - 1
        while (top > 0 && sum[top] == 0.0) top--
        return if (size == 0 || sum[top] == 0.0) {
            0
        } else if (sum[top] > 0.0) {
            1
        } else {
            -1
        }
    }

    private companion object {
        /** Half the spacing of 64-bit floats near one. */
        const val EPSILON = 1.1102230246251565e-16

        /** Shewchuk's bounds on the rounding error of the two estimates, as shares of the size of their terms. */
        const val PLANE_BOUND = (7.0 + 56.0 * EPSILON) * EPSILON
        const val LINE_BOUND = (3.0 + 16.0 * EPSILON) * EPSILON
        const val CIRCLE_BOUND = (10.0 + 96.0 * EPSILON) * EPSILON

        /** 2^27 + 1, which splits a 53-bit float into two halves that multiply without rounding. */
        const val SPLITTER = 134217729.0
    }
}
