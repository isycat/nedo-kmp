package com.isycat.nedo.sim

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Closest points between the primitives of a triangle mesh. Each routine writes into this object and allocates nothing,
 * so one instance serves one thread.
 *
 * Ported from `triangle_closest_point` of the NeDO reference and `closest_point_edge_edge` of Warp (both Apache 2.0).
 *
 * @property edgeEpsilon the squared length below which an edge counts as a point, m².
 */
internal class Closest(private val edgeEpsilon: Double) {
    /** After [onTriangle]: the closest point (0..2) and its barycentric weights on a, b, c (3..5). */
    val out = DoubleArray(6)

    /** After [betweenEdges]: how far along each edge the closest points lie, from 0 to 1. */
    var s = 0.0
    var t = 0.0

    private var px = 0.0
    private var py = 0.0
    private var pz = 0.0
    private var best = 0.0

    /** Sets the point that [onTriangle] measures from. */
    fun from(x: DoubleArray, at: Int): Closest {
        px = x[at]
        py = x[at + 1]
        pz = x[at + 2]
        return this
    }

    /** The point of the triangle with corners at offsets [a], [b], [c] of [x] closest to the point set by [from]. */
    fun onTriangle(x: DoubleArray, a: Int, b: Int, c: Int) {
        val abx = x[b] - x[a]
        val aby = x[b + 1] - x[a + 1]
        val abz = x[b + 2] - x[a + 2]
        val acx = x[c] - x[a]
        val acy = x[c + 1] - x[a + 1]
        val acz = x[c + 2] - x[a + 2]
        val nx = aby * acz - abz * acy
        val ny = abz * acx - abx * acz
        val nz = abx * acy - aby * acx
        val areaSquared = nx * nx + ny * ny + nz * nz
        val apx = px - x[a]
        val apy = py - x[a + 1]
        val apz = pz - x[a + 2]
        if (areaSquared > 0.0) {
            // cross(ap, ac) . n and cross(ab, ap) . n
            val v = ((apy * acz - apz * acy) * nx + (apz * acx - apx * acz) * ny + (apx * acy - apy * acx) * nz) / areaSquared
            val w = ((aby * apz - abz * apy) * nx + (abz * apx - abx * apz) * ny + (abx * apy - aby * apx) * nz) / areaSquared
            val u = 1.0 - v - w
            if (min(u, min(v, w)) >= 0.0) {
                out[0] = x[a] + v * abx + w * acx
                out[1] = x[a + 1] + v * aby + w * acy
                out[2] = x[a + 2] + v * abz + w * acz
                out[3] = u
                out[4] = v
                out[5] = w
                return
            }
        }
        out[0] = x[a]
        out[1] = x[a + 1]
        out[2] = x[a + 2]
        out[3] = 1.0
        out[4] = 0.0
        out[5] = 0.0
        best = apx * apx + apy * apy + apz * apz
        side(x, a, b, 0, 1)
        side(x, b, c, 1, 2)
        side(x, c, a, 2, 0)
    }

    /** Takes the closest point of the side i-j, when it is closer than the best so far. */
    private fun side(x: DoubleArray, i: Int, j: Int, slotI: Int, slotJ: Int) {
        val ex = x[j] - x[i]
        val ey = x[j + 1] - x[i + 1]
        val ez = x[j + 2] - x[i + 2]
        val lengthSquared = ex * ex + ey * ey + ez * ez
        if (lengthSquared <= 0.0) return
        val along = (((px - x[i]) * ex + (py - x[i + 1]) * ey + (pz - x[i + 2]) * ez) / lengthSquared).coerceIn(0.0, 1.0)
        val qx = x[i] + along * ex
        val qy = x[i + 1] + along * ey
        val qz = x[i + 2] + along * ez
        val distance = (px - qx) * (px - qx) + (py - qy) * (py - qy) + (pz - qz) * (pz - qz)
        if (distance >= best) return
        best = distance
        out[0] = qx
        out[1] = qy
        out[2] = qz
        out[3] = 0.0
        out[4] = 0.0
        out[5] = 0.0
        out[3 + slotI] = 1.0 - along
        out[3 + slotJ] = along
    }

    /** Where the edges p-q and c-d of [x] come closest: [s] along p-q and [t] along c-d. */
    fun betweenEdges(x: DoubleArray, p: Int, q: Int, c: Int, d: Int) {
        val ux = x[q] - x[p]
        val uy = x[q + 1] - x[p + 1]
        val uz = x[q + 2] - x[p + 2]
        val vx = x[d] - x[c]
        val vy = x[d + 1] - x[c + 1]
        val vz = x[d + 2] - x[c + 2]
        val rx = x[p] - x[c]
        val ry = x[p + 1] - x[c + 1]
        val rz = x[p + 2] - x[c + 2]
        val a = ux * ux + uy * uy + uz * uz
        val e = vx * vx + vy * vy + vz * vz
        val f = vx * rx + vy * ry + vz * rz
        val along = ux * rx + uy * ry + uz * rz
        s = 0.0
        t = 0.0
        if (a <= edgeEpsilon) {
            if (e > edgeEpsilon) t = (f / e).coerceIn(0.0, 1.0)
        } else if (e <= edgeEpsilon) {
            s = (-along / a).coerceIn(0.0, 1.0)
        } else {
            val b = ux * vx + uy * vy + uz * vz
            val denominator = a * e - b * b
            s = if (denominator > 0.0) ((b * f - along * e) / denominator).coerceIn(0.0, 1.0) else 0.0
            t = (b * s + f) / e
            if (t < 0.0) {
                t = 0.0
                s = (-along / a).coerceIn(0.0, 1.0)
            } else if (t > 1.0) {
                t = 1.0
                s = ((b - along) / a).coerceIn(0.0, 1.0)
            }
        }
    }
}

internal fun maxAbs(x: Double, y: Double, z: Double): Double = max(abs(x), max(abs(y), abs(z)))
