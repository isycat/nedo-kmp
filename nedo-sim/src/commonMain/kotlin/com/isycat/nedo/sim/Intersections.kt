package com.isycat.nedo.sim

import com.isycat.nedo.exact.Exact
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Says, without rounding error, whether a mesh passes through itself or the collider: whether any edge meets a triangle
 * it shares no vertex with. Touching counts as meeting. This is the check that the solver's guarantee is tested against.
 *
 * Collider edges against collider triangles are not looked at: the collider is given, not solved.
 * One check costs O(N + C) for N primitives and C pairs of an edge and a triangle whose boxes overlap.
 */
public class Intersections(private val mesh: CollisionMesh) {
    private val exact = Exact()
    private val grid = BoxGrid()
    private val boxes = DoubleArray(6 * mesh.faceCount)
    private val low = DoubleArray(3)
    private var edge = -1
    private var face = -1

    /** After [count] found something: the first edge and triangle that meet, or -1. */
    public val firstEdge: Int get() = edge
    public val firstFace: Int get() = face

    /** How many pairs of an edge and a triangle meet at the positions [x]. */
    public fun count(x: DoubleArray): Int {
        edge = -1
        face = -1
        var longest = 0.0
        for (f in 0 until mesh.faceCount) {
            for (axis in 0 until 3) {
                val a = x[3 * mesh.faces[3 * f] + axis]
                val b = x[3 * mesh.faces[3 * f + 1] + axis]
                val c = x[3 * mesh.faces[3 * f + 2] + axis]
                boxes[6 * f + axis] = min(a, min(b, c))
                boxes[6 * f + 3 + axis] = max(a, max(b, c))
                longest = max(longest, boxes[6 * f + 3 + axis] - boxes[6 * f + axis])
            }
        }
        grid.frame(x, mesh.vertexCount, max(longest, Double.MIN_VALUE), CELLS_PER_FACE * mesh.faceCount + MIN_CELLS)
        grid.fill(mesh.faceCount, boxes)
        var found = 0
        for (e in 0 until mesh.edgeCount) found += meetingFaces(x, e)
        return found
    }

    private fun meetingFaces(x: DoubleArray, e: Int): Int {
        val p = 3 * mesh.edges[2 * e]
        val q = 3 * mesh.edges[2 * e + 1]
        var found = 0
        for (cz in grid.column(2, min(x[p + 2], x[q + 2]))..grid.column(2, max(x[p + 2], x[q + 2]))) {
            for (cy in grid.column(1, min(x[p + 1], x[q + 1]))..grid.column(1, max(x[p + 1], x[q + 1]))) {
                for (cx in grid.column(0, min(x[p], x[q]))..grid.column(0, max(x[p], x[q]))) {
                    found += meetingFacesOfCell(x, e, grid.index(cx, cy, cz))
                }
            }
        }
        return found
    }

    private fun meetingFacesOfCell(x: DoubleArray, e: Int, cell: Int): Int {
        val p = 3 * mesh.edges[2 * e]
        val q = 3 * mesh.edges[2 * e + 1]
        var found = 0
        for (i in grid.start[cell] until grid.start[cell + 1]) {
            val f = grid.items[i]
            val a = 3 * mesh.faces[3 * f]
            val b = 3 * mesh.faces[3 * f + 1]
            val c = 3 * mesh.faces[3 * f + 2]
            val solved = e < mesh.clothEdgeCount || f < mesh.clothFaceCount
            val shared = a == p || b == p || c == p || a == q || b == q || c == q
            val looked = solved && !shared && overlapCell(x, p, q, 6 * f) == cell
            if (!looked || !meets(x, p, q, a, b, c)) continue
            if (edge < 0) {
                edge = e
                face = f
            }
            found++
        }
        return found
    }

    /**
     * The cell that holds the low corner of where the box of the segment p-q and the box at offset [box] overlap, or -1
     * when they do not. A pair is looked at in that cell alone, and so once.
     */
    private fun overlapCell(x: DoubleArray, p: Int, q: Int, box: Int): Int {
        var apart = false
        for (axis in 0 until 3) {
            low[axis] = max(min(x[p + axis], x[q + axis]), boxes[box + axis])
            apart = apart || low[axis] > min(max(x[p + axis], x[q + axis]), boxes[box + 3 + axis])
        }
        return if (apart) -1 else grid.cellOf(low[0], low[1], low[2])
    }

    /** Whether the segment p-q meets the triangle a-b-c, all offsets into [x]. */
    internal fun meets(x: DoubleArray, p: Int, q: Int, a: Int, b: Int, c: Int): Boolean {
        val above = exact.side(x, a, b, c, p)
        val below = exact.side(x, a, b, c, q)
        return when {
            above == 0 && below == 0 -> meetsInPlane(x, p, q, a, b, c)
            above * below > 0 -> false
            // The segment crosses the triangle's plane: it meets the triangle when it passes all three sides the same way.
            else -> sameWay(exact.side(x, p, q, a, b), exact.side(x, p, q, b, c), exact.side(x, p, q, c, a))
        }
    }

    /** Whether three signs do not disagree: none is positive while another is negative. */
    private fun sameWay(first: Int, second: Int, third: Int): Boolean {
        val low = min(first, min(second, third))
        val high = max(first, max(second, third))
        return low >= 0 || high <= 0
    }

    /** The same question when the segment lies in the triangle's plane, answered in the two coordinates that show it best. */
    private fun meetsInPlane(x: DoubleArray, p: Int, q: Int, a: Int, b: Int, c: Int): Boolean {
        val nx = abs((x[b + 1] - x[a + 1]) * (x[c + 2] - x[a + 2]) - (x[b + 2] - x[a + 2]) * (x[c + 1] - x[a + 1]))
        val ny = abs((x[b + 2] - x[a + 2]) * (x[c] - x[a]) - (x[b] - x[a]) * (x[c + 2] - x[a + 2]))
        val nz = abs((x[b] - x[a]) * (x[c + 1] - x[a + 1]) - (x[b + 1] - x[a + 1]) * (x[c] - x[a]))
        val u = if (nx >= ny && nx >= nz) 1 else 0
        val v = if (nz >= nx && nz >= ny && u == 0) 1 else 2
        val within = inside(x, p, a, b, c, u, v) || inside(x, q, a, b, c, u, v)
        return within || crosses(x, p, q, a, b, u, v) || crosses(x, p, q, b, c, u, v) || crosses(x, p, q, c, a, u, v)
    }

    private fun inside(x: DoubleArray, p: Int, a: Int, b: Int, c: Int, u: Int, v: Int): Boolean =
        sameWay(exact.side2(x, a, b, p, u, v), exact.side2(x, b, c, p, u, v), exact.side2(x, c, a, p, u, v))

    /** Whether the segments p-q and a-b meet, in the coordinates [u] and [v]. */
    private fun crosses(x: DoubleArray, p: Int, q: Int, a: Int, b: Int, u: Int, v: Int): Boolean {
        val pa = exact.side2(x, p, q, a, u, v)
        val pb = exact.side2(x, p, q, b, u, v)
        val ap = exact.side2(x, a, b, p, u, v)
        val aq = exact.side2(x, a, b, q, u, v)
        if (pa or pb or ap or aq == 0) {
            // On one line: they meet when their spans overlap in both coordinates.
            return overlap(x[p + u], x[q + u], x[a + u], x[b + u]) && overlap(x[p + v], x[q + v], x[a + v], x[b + v])
        }
        return pa * pb <= 0 && ap * aq <= 0
    }

    private fun overlap(a: Double, b: Double, c: Double, d: Double): Boolean = max(min(a, b), min(c, d)) <= min(max(a, b), max(c, d))

    private companion object {
        const val CELLS_PER_FACE = 4
        const val MIN_CELLS = 64
    }
}
