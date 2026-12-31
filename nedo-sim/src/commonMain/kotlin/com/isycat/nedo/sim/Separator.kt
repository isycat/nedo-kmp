package com.isycat.nedo.sim

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Finds a plane between two primitives that are apart: a vertex and a triangle, or two edges. The plane is certified,
 * not assumed: a direction counts only when every point of one primitive lies strictly beyond every point of the other
 * along it.
 *
 * Ported from `nedo/collision/separators.py` of the NeDO reference, which adapted it from Newton
 * (Copyright (c) 2025-2026 The Newton Developers, Apache 2.0; see third-party/README.md).
 * One instance serves one thread, and no call allocates.
 */
internal class Separator {
    /** After a search: the unit direction from the second primitive to the first. */
    val normal = DoubleArray(3)

    /** After a search: the point of the second primitive furthest along [normal]. */
    val support = DoubleArray(3)

    /** After a search: the distance between the primitives along [normal], or zero when no plane was found. */
    var gap = 0.0
        private set

    private val closest = Closest(SMALL * SMALL)
    private val near = IntArray(3)
    private var nearCount = 0
    private val far = IntArray(3)
    private var farCount = 0
    private val axis = DoubleArray(3)
    private val first = DoubleArray(3)
    private val face = DoubleArray(3)
    private val tried = DoubleArray(3)
    private var triedSupport = 0
    private var triedGap = 0.0
    private var x = DoubleArray(0)

    /** The margin, m, that primitives with coordinates up to [scale] are kept apart by: what 32-bit floats can resolve. */
    fun margin(scale: Double): Double = max(MARGIN, ULPS * FLOAT_EPSILON * scale)

    /** The margin for the four points at offsets [a], [b], [c], [d] of [x]. */
    fun marginOf(x: DoubleArray, a: Int, b: Int, c: Int, d: Int): Double {
        var scale = 1.0
        for (axis in 0 until 3) {
            scale = max(scale, max(max(abs(x[a + axis]), abs(x[b + axis])), max(abs(x[c + axis]), abs(x[d + axis]))))
        }
        return margin(scale)
    }

    /** Looks for a plane between the vertex at offset [v] of [x] and the triangle a-b-c. */
    fun vertexTriangle(x: DoubleArray, v: Int, a: Int, b: Int, c: Int, margin: Double) {
        this.x = x
        near[0] = v
        nearCount = 1
        far[0] = a
        far[1] = b
        far[2] = c
        farCount = 3
        closest.from(x, v).onTriangle(x, a, b, c)
        for (i in 0 until 3) axis[i] = x[v + i] - closest.out[i]
        gap = 0.0
        if (certifyEitherWay()) take()
        if (gap >= 2.0 * margin) return
        // The closest point gave no clear plane: try the triangle's own plane and the planes through its sides.
        featureCross(b, a, c, a, face)
        for (attempt in 0 until 4) {
            when (attempt) {
                0 -> face.copyInto(axis)
                1 -> crossWithEdge(face, b, a)
                2 -> crossWithEdge(face, c, a)
                else -> crossWithEdge(face, c, b)
            }
            if (certifyEitherWay() && triedGap > gap) take()
        }
    }

    /** Looks for a plane between the edges a0-a1 and b0-b1 of [x]. */
    fun edgeEdge(x: DoubleArray, a0: Int, a1: Int, b0: Int, b1: Int, margin: Double) {
        this.x = x
        near[0] = a0
        near[1] = a1
        nearCount = 2
        far[0] = b0
        far[1] = b1
        farCount = 2
        closest.betweenEdges(x, a0, a1, b0, b1)
        for (i in 0 until 3) {
            first[i] = x[a0 + i] + closest.s * (x[a1 + i] - x[a0 + i]) - x[b0 + i] - closest.t * (x[b1 + i] - x[b0 + i])
        }
        first.copyInto(axis)
        gap = 0.0
        if (certifyEitherWay()) take()
        if (gap >= 2.0 * margin) return
        for (attempt in 1 until 8) {
            when (attempt) {
                1 -> featureCross(b1, b0, a1, a0, axis)
                2 -> fromSegment(a0, b0, b1, 1.0)
                3 -> fromSegment(a1, b0, b1, 1.0)
                4 -> fromSegment(b0, a0, a1, -1.0)
                5 -> fromSegment(b1, a0, a1, -1.0)
                6 -> acrossEdge(a0, a1)
                else -> acrossEdge(b0, b1)
            }
            if (certifyEitherWay() && triedGap > gap) take()
        }
    }

    private fun take() {
        tried.copyInto(normal)
        for (i in 0 until 3) support[i] = x[triedSupport + i]
        gap = triedGap
    }

    private fun certifyEitherWay(): Boolean = certify(1.0) || certify(-1.0)

    /** Whether [axis], turned by [sign], separates the primitives. The direction, support and gap go to the `tried` fields. */
    private fun certify(sign: Double): Boolean {
        val length = sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2])
        triedGap = 0.0
        if (length <= SMALL) return false
        for (i in 0 until 3) tried[i] = sign * axis[i] / length
        val origin = far[0]
        var nearest = Double.POSITIVE_INFINITY
        for (k in 0 until nearCount) nearest = minOf(nearest, along(near[k], origin))
        var furthest = 0.0
        triedSupport = origin
        for (k in 1 until farCount) {
            val reach = along(far[k], origin)
            if (reach > furthest) {
                furthest = reach
                triedSupport = far[k]
            }
        }
        triedGap = nearest - furthest
        return triedGap > 0.0
    }

    /** How far the point at offset [p] lies beyond the point at [origin] along the tried direction. */
    private fun along(p: Int, origin: Int): Double =
        tried[0] * (x[p] - x[origin]) + tried[1] * (x[p + 1] - x[origin + 1]) + tried[2] * (x[p + 2] - x[origin + 2])

    /** The unit cross product of the edges u1-u0 and v1-v0 into [out], or zero when either is a point or they are parallel. */
    private fun featureCross(u1: Int, u0: Int, v1: Int, v0: Int, out: DoubleArray) {
        val ux = x[u1] - x[u0]
        val uy = x[u1 + 1] - x[u0 + 1]
        val uz = x[u1 + 2] - x[u0 + 2]
        val vx = x[v1] - x[v0]
        val vy = x[v1 + 1] - x[v0 + 1]
        val vz = x[v1 + 2] - x[v0 + 2]
        val u2 = ux * ux + uy * uy + uz * uz
        val v2 = vx * vx + vy * vy + vz * vz
        val cx = uy * vz - uz * vy
        val cy = uz * vx - ux * vz
        val cz = ux * vy - uy * vx
        val c2 = cx * cx + cy * cy + cz * cz
        val usable = u2 > SMALL * SMALL && v2 > SMALL * SMALL && c2 > PARALLEL * u2 * v2
        val scale = if (usable) 1.0 / sqrt(c2) else 0.0
        out[0] = cx * scale
        out[1] = cy * scale
        out[2] = cz * scale
    }

    /** [axis] = [normal] x (the edge from offset [from] to offset [to]). */
    private fun crossWithEdge(normal: DoubleArray, to: Int, from: Int) {
        val ex = x[to] - x[from]
        val ey = x[to + 1] - x[from + 1]
        val ez = x[to + 2] - x[from + 2]
        axis[0] = normal[1] * ez - normal[2] * ey
        axis[1] = normal[2] * ex - normal[0] * ez
        axis[2] = normal[0] * ey - normal[1] * ex
    }

    /** [axis] = [sign] times the vector from the closest point of the segment a-b to the point p. */
    private fun fromSegment(p: Int, a: Int, b: Int, sign: Double) {
        val dx = x[b] - x[a]
        val dy = x[b + 1] - x[a + 1]
        val dz = x[b + 2] - x[a + 2]
        val d2 = dx * dx + dy * dy + dz * dz
        var t = 0.0
        if (d2 > SMALL * SMALL) {
            // Measured from the nearer end, which loses fewer digits.
            val fromA = squaredDistance(p, a) <= squaredDistance(p, b)
            val base = if (fromA) a else b
            val reach = ((x[p] - x[base]) * dx + (x[p + 1] - x[base + 1]) * dy + (x[p + 2] - x[base + 2]) * dz) / d2
            t = if (fromA) reach.coerceIn(0.0, 1.0) else 1.0 - (-reach).coerceIn(0.0, 1.0)
        }
        axis[0] = sign * (x[p] - x[a] - t * dx)
        axis[1] = sign * (x[p + 1] - x[a + 1] - t * dy)
        axis[2] = sign * (x[p + 2] - x[a + 2] - t * dz)
    }

    private fun squaredDistance(p: Int, q: Int): Double {
        val dx = x[p] - x[q]
        val dy = x[p + 1] - x[q + 1]
        val dz = x[p + 2] - x[q + 2]
        return dx * dx + dy * dy + dz * dz
    }

    /** [axis] = the closest-point direction [first] with its part along the edge a-b removed. */
    private fun acrossEdge(a: Int, b: Int) {
        val dx = x[b] - x[a]
        val dy = x[b + 1] - x[a + 1]
        val dz = x[b + 2] - x[a + 2]
        val d2 = dx * dx + dy * dy + dz * dz
        val share = if (d2 > SMALL * SMALL) (first[0] * dx + first[1] * dy + first[2] * dz) / d2 else 0.0
        val keep = if (d2 > SMALL * SMALL) 1.0 else 0.0
        axis[0] = keep * (first[0] - share * dx)
        axis[1] = keep * (first[1] - share * dy)
        axis[2] = keep * (first[2] - share * dz)
    }

    private companion object {
        /** Below this length, m, a vector has no direction. */
        const val SMALL = 1e-9

        /** The least margin primitives are kept apart by, m. */
        const val MARGIN = 1e-6

        /** The spacing of 32-bit floats near one, and how many such spacings the margin never falls below. */
        const val FLOAT_EPSILON = 1.1920929e-7
        const val ULPS = 4.0

        /** Two directions whose cross product is shorter than the square root of this times their lengths are parallel. */
        const val PARALLEL = 1e-8
    }
}
