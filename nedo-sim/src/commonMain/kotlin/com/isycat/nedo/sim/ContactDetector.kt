package com.isycat.nedo.sim

import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/**
 * Finds the pairs of primitives that lie within a distance of each other: vertices against triangles, and edges against
 * edges. Primitives are sorted into a uniform grid whose cells are as wide as that distance.
 *
 * Pairs of two collider primitives are never reported: the collider is not solved. Pairs of two cloth primitives are
 * reported when [selfContact] is on and [filter] does not leave them out, and are marked as pushing each other unless
 * [pushFilter] leaves them out.
 *
 * One search costs O(N + P k) for N primitives and P reported pairs, where k is the share of candidates the grid offers
 * that turn out too far apart, a small constant for cloth of even resolution.
 */
public class ContactDetector(
    private val mesh: CollisionMesh,
    private val filter: ContactFilter?,
    private val selfContact: Boolean = true,
    private val pushFilter: ContactFilter? = null,
) {
    private val closest = Closest(SMALL * SMALL)
    private val grid = BoxGrid()
    private var boxes = DoubleArray(0)
    private val low = DoubleArray(3)
    private val from = IntArray(3)
    private val to = IntArray(3)

    /** How many candidate pairs the last search measured exactly, for tests that count work. */
    public var measured: Long = 0
        private set

    /** Replaces the contents of [pairs] with every pair closer than [radius] at the positions [x]. */
    public fun detect(x: DoubleArray, radius: Double, pairs: ContactPairs) {
        require(radius > 0.0) { "the search distance must be positive" }
        pairs.clear()
        measured = 0
        grid.frame(x, mesh.vertexCount, radius, CELLS_PER_PRIMITIVE * (mesh.faceCount + mesh.edgeCount) + MIN_CELLS)
        vertexFace(x, radius, pairs)
        edgeEdge(x, radius, pairs)
    }

    private fun vertexFace(x: DoubleArray, radius: Double, pairs: ContactPairs) {
        if (boxes.size < 6 * max(mesh.faceCount, mesh.edgeCount)) boxes = DoubleArray(6 * max(mesh.faceCount, mesh.edgeCount))
        for (f in 0 until mesh.faceCount) {
            val a = 3 * mesh.faces[3 * f]
            val b = 3 * mesh.faces[3 * f + 1]
            val c = 3 * mesh.faces[3 * f + 2]
            for (axis in 0 until 3) {
                boxes[6 * f + axis] = min(x[a + axis], min(x[b + axis], x[c + axis])) - radius
                boxes[6 * f + 3 + axis] = max(x[a + axis], max(x[b + axis], x[c + axis])) + radius
            }
        }
        grid.fill(mesh.faceCount, boxes)
        for (v in 0 until mesh.vertexCount) {
            val cell = grid.cellOf(x[3 * v], x[3 * v + 1], x[3 * v + 2])
            for (i in grid.start[cell] until grid.start[cell + 1]) vertexAgainstFace(x, v, grid.items[i], radius, pairs)
        }
    }

    private fun vertexAgainstFace(x: DoubleArray, v: Int, f: Int, radius: Double, pairs: ContactPairs) {
        val p = 3 * v
        val cloth = v < mesh.clothVertexCount && f < mesh.clothFaceCount
        val looked = inside(p, x, 6 * f) && wanted(v < mesh.clothVertexCount, f < mesh.clothFaceCount) && !touches(v, f)
        if (!looked || (cloth && filter?.skipsVertexFace(v, f) == true)) return
        measured++
        closest.from(x, p).onTriangle(x, 3 * mesh.faces[3 * f], 3 * mesh.faces[3 * f + 1], 3 * mesh.faces[3 * f + 2])
        val dx = x[p] - closest.out[0]
        val dy = x[p + 1] - closest.out[1]
        val dz = x[p + 2] - closest.out[2]
        if (dx * dx + dy * dy + dz * dz < radius * radius) {
            pairs.addVertexFace(v, f, !cloth || pushFilter?.skipsVertexFace(v, f) != true)
        }
    }

    /** Whether the point at offset [p] of [x] lies in the box at offset [box] of [boxes]. */
    private fun inside(p: Int, x: DoubleArray, box: Int): Boolean = x[p] >= boxes[box] && x[p] <= boxes[box + 3] &&
        x[p + 1] >= boxes[box + 1] && x[p + 1] <= boxes[box + 4] &&
        x[p + 2] >= boxes[box + 2] && x[p + 2] <= boxes[box + 5]

    /** Whether a pair is looked for at all, given which of its two primitives belong to the cloth. */
    private fun wanted(firstIsCloth: Boolean, secondIsCloth: Boolean): Boolean =
        if (firstIsCloth && secondIsCloth) selfContact else firstIsCloth || secondIsCloth

    private fun touches(vertex: Int, face: Int): Boolean =
        mesh.faces[3 * face] == vertex || mesh.faces[3 * face + 1] == vertex || mesh.faces[3 * face + 2] == vertex

    private fun edgeEdge(x: DoubleArray, radius: Double, pairs: ContactPairs) {
        for (e in 0 until mesh.edgeCount) {
            val a = 3 * mesh.edges[2 * e]
            val b = 3 * mesh.edges[2 * e + 1]
            for (axis in 0 until 3) {
                boxes[6 * e + axis] = min(x[a + axis], x[b + axis])
                boxes[6 * e + 3 + axis] = max(x[a + axis], x[b + axis])
            }
        }
        grid.fill(mesh.edgeCount, boxes)
        for (e in 0 until mesh.edgeCount) {
            for (axis in 0 until 3) {
                from[axis] = grid.column(axis, boxes[6 * e + axis] - radius)
                to[axis] = grid.column(axis, boxes[6 * e + 3 + axis] + radius)
            }
            for (cell in 0 until (to[0] - from[0] + 1) * (to[1] - from[1] + 1) * (to[2] - from[2] + 1)) {
                val wide = to[0] - from[0] + 1
                val deep = to[1] - from[1] + 1
                edgesOfCell(
                    x,
                    e,
                    grid.index(from[0] + cell % wide, from[1] + cell / wide % deep, from[2] + cell / (wide * deep)),
                    radius,
                    pairs,
                )
            }
        }
    }

    /** Pairs edge [e] with the later edges listed in grid cell [cell]. */
    private fun edgesOfCell(x: DoubleArray, e: Int, cell: Int, radius: Double, pairs: ContactPairs) {
        for (i in grid.start[cell] until grid.start[cell + 1]) {
            val other = grid.items[i]
            val cloth = e < mesh.clothEdgeCount && other < mesh.clothEdgeCount
            val looked = other > e && wanted(e < mesh.clothEdgeCount, other < mesh.clothEdgeCount) && !joined(e, other)
            val skipped = cloth && filter?.skipsEdgeEdge(e, other) == true
            if (!looked || skipped || overlapCell(6 * e, 6 * other, radius) != cell) continue
            measured++
            if (edgeDistanceSquared(x, e, other) < radius * radius) {
                pairs.addEdgeEdge(e, other, !cloth || pushFilter?.skipsEdgeEdge(e, other) != true)
            }
        }
    }

    /**
     * The cell that holds the low corner of where box [a], grown by [radius], and box [b] overlap, or -1 when they do
     * not. Two edges can share several cells, and the pair is taken in that one alone, so that it is taken once.
     */
    private fun overlapCell(a: Int, b: Int, radius: Double): Int {
        var apart = false
        for (axis in 0 until 3) {
            low[axis] = max(boxes[a + axis] - radius, boxes[b + axis])
            apart = apart || low[axis] > min(boxes[a + 3 + axis] + radius, boxes[b + 3 + axis])
        }
        return if (apart) -1 else grid.cellOf(low[0], low[1], low[2])
    }

    private fun joined(first: Int, second: Int): Boolean {
        val a = mesh.edges[2 * first]
        val b = mesh.edges[2 * first + 1]
        val c = mesh.edges[2 * second]
        val d = mesh.edges[2 * second + 1]
        return a == c || a == d || b == c || b == d
    }

    private fun edgeDistanceSquared(x: DoubleArray, first: Int, second: Int): Double {
        val a = 3 * mesh.edges[2 * first]
        val b = 3 * mesh.edges[2 * first + 1]
        val c = 3 * mesh.edges[2 * second]
        val d = 3 * mesh.edges[2 * second + 1]
        closest.betweenEdges(x, a, b, c, d)
        var sum = 0.0
        for (axis in 0 until 3) {
            val gap = x[a + axis] + closest.s * (x[b + axis] - x[a + axis]) - x[c + axis] - closest.t * (x[d + axis] - x[c + axis])
            sum += gap * gap
        }
        return sum
    }

    private companion object {
        /** Below this length, m, an edge is a point. */
        const val SMALL = 1e-9

        /** The grid is never finer than this many cells per primitive, so that an empty scene stays cheap. */
        const val CELLS_PER_PRIMITIVE = 4
        const val MIN_CELLS = 64
    }
}

/**
 * A uniform grid of boxes: each cell lists the boxes that overlap it, stored end to end.
 * Filling it costs O(N c + C) for N boxes that each overlap c cells, and C cells.
 */
internal class BoxGrid {
    var start = IntArray(1)
        private set
    var items = IntArray(0)
        private set

    val origin = DoubleArray(3)
    val size = IntArray(3) { 1 }
    var perMetre = 1.0
        private set

    /** Lays the grid over the first [count] points of [x], with cells at least [cell] wide and at most [budget] of them. */
    fun frame(x: DoubleArray, count: Int, cell: Double, budget: Int) {
        val high = DoubleArray(3) { Double.NEGATIVE_INFINITY }
        origin.fill(Double.POSITIVE_INFINITY)
        for (v in 0 until count) {
            for (axis in 0 until 3) {
                origin[axis] = min(origin[axis], x[3 * v + axis])
                high[axis] = max(high[axis], x[3 * v + axis])
            }
        }
        var width = cell
        while (true) {
            var cells = 1L
            for (axis in 0 until 3) {
                size[axis] = max(1, ceil((high[axis] - origin[axis]) / width).toInt())
                cells *= size[axis]
            }
            if (cells <= budget) break
            width *= 2.0
        }
        perMetre = 1.0 / width
    }

    /** The cell along [axis] that holds the coordinate [value], or the nearest one when it lies outside the grid. */
    fun column(axis: Int, value: Double): Int = floor((value - origin[axis]) * perMetre).toInt().coerceIn(0, size[axis] - 1)

    fun index(cx: Int, cy: Int, cz: Int): Int = (cz * size[1] + cy) * size[0] + cx

    fun cellOf(x: Double, y: Double, z: Double): Int = index(column(0, x), column(1, y), column(2, z))

    /** Lists the first [count] boxes of [boxes], six numbers each (low corner, high corner), in the cells they overlap. */
    fun fill(count: Int, boxes: DoubleArray) {
        val cells = size[0] * size[1] * size[2]
        if (start.size < cells + 1) start = IntArray(cells + 1)
        start.fill(0, 0, cells + 1)
        visit(count, boxes) { cell, _ -> start[cell + 1]++ }
        for (cell in 0 until cells) start[cell + 1] += start[cell]
        if (items.size < start[cells]) items = IntArray(start[cells])
        val next = start.copyOf(cells)
        visit(count, boxes) { cell, box -> items[next[cell]++] = box }
    }

    private inline fun visit(count: Int, boxes: DoubleArray, action: (cell: Int, box: Int) -> Unit) {
        for (box in 0 until count) {
            val at = 6 * box
            val x0 = column(0, boxes[at])
            val y0 = column(1, boxes[at + 1])
            val z0 = column(2, boxes[at + 2])
            val wide = column(0, boxes[at + 3]) - x0 + 1
            val deep = column(1, boxes[at + 4]) - y0 + 1
            val tall = column(2, boxes[at + 5]) - z0 + 1
            for (cell in 0 until wide * deep * tall) {
                action(
                    index(x0 + cell % wide, y0 + cell / wide % deep, z0 + cell / (wide * deep)),
                    box,
                )
            }
        }
    }
}
