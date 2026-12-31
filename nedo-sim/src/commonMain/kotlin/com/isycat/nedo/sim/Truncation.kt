package com.isycat.nedo.sim

import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * The pairs found around a set of positions. It stays valid while every vertex stays within the truncation radius of
 * [reference]: two primitives that were not close enough to be listed cannot meet inside that radius.
 */
public class ContactSnapshot(vertexCount: Int) {
    public val reference: DoubleArray = DoubleArray(3 * vertexCount)
    public val pairs: ContactPairs = ContactPairs()
}

/**
 * Planar Divide and Truncate: cuts a proposed move short so that no vertex passes through a triangle and no edge
 * through an edge.
 *
 * Every listed pair of primitives is divided by a plane between them, placed by how fast each side approaches. Each
 * vertex may go at most a share [gamma] of the way to the planes of its pairs, and at most [radius] from where the pairs
 * were found. A mesh that starts free of intersections therefore stays free of them, whatever move is proposed.
 *
 * Ported from `nedo/collision/dat.py` of the NeDO reference, which adapted it from Newton
 * (Copyright (c) 2025-2026 The Newton Developers, Apache 2.0; see third-party/README.md).
 * One projection costs O(V + P) for V vertices and P listed pairs.
 *
 * @property queryRadius the distance within which the pairs of a snapshot were searched, m.
 * @property gamma the share of the way to a dividing plane a vertex may go in one projection, between 0 and 1.
 */
public class Truncation(private val mesh: CollisionMesh, public val queryRadius: Double, public val gamma: Double = 0.85) {
    /** How far a vertex may go from a snapshot's reference before the pairs must be searched again, m. */
    public val radius: Double = gamma * queryRadius * 0.5

    private val separator = Separator()
    private val displacement = DoubleArray(3 * mesh.vertexCount)
    private val fractions = DoubleArray(mesh.vertexCount)
    private val motion = DoubleArray(mesh.vertexCount)
    private val pad = DoubleArray(mesh.vertexCount)
    private val faceBoxes = DoubleArray(6 * mesh.faceCount)
    private val faceMotion = DoubleArray(mesh.faceCount)
    private val edgeBoxes = DoubleArray(6 * mesh.edgeCount)
    private val edgeMotion = DoubleArray(mesh.edgeCount)
    private val normal = DoubleArray(3)
    private val plane = DoubleArray(3)
    private var margin = 0.0

    init {
        require(gamma > 0.0 && gamma < 1.0) { "gamma must lie between 0 and 1 for the guarantee to hold" }
    }

    /** How many pairs the last projection divided by a plane, after skipping those too far apart to meet. */
    public var divided: Int = 0
        private set

    /**
     * Moves every vertex from [current] toward [proposed] as far as is safe, and writes the result to [out], which may
     * be [proposed] itself.
     *
     * @return whether the pairs must be searched again before the next projection: a vertex was stopped at, or has
     * reached, the edge of the region the snapshot covers. A vertex stopped by a dividing plane does not ask for it.
     */
    public fun project(snapshot: ContactSnapshot, current: DoubleArray, proposed: DoubleArray, out: DoubleArray): Boolean {
        var moving = false
        for (v in 0 until mesh.vertexCount) {
            var squared = 0.0
            var scale = 1.0
            for (axis in 0 until 3) {
                val d = proposed[3 * v + axis] - current[3 * v + axis]
                displacement[3 * v + axis] = d
                squared += d * d
                scale = max(scale, kotlin.math.abs(current[3 * v + axis]))
            }
            fractions[v] = 1.0
            motion[v] = sqrt(squared)
            pad[v] = (motion[v] + BOX_MARGINS * separator.margin(scale)) * SLACK + BOX_SCALE * scale
            moving = moving || squared > 0.0
        }
        divided = 0
        val pairs = snapshot.pairs
        if (moving && pairs.vertexFaceCount > 0) {
            bounds(current, mesh.faces, 3, faceBoxes, faceMotion)
            for (p in 0 until pairs.vertexFaceCount) vertexFace(current, pairs.vertex[p], pairs.face[p])
        }
        if (moving && pairs.edgeEdgeCount > 0) {
            bounds(current, mesh.edges, 2, edgeBoxes, edgeMotion)
            for (p in 0 until pairs.edgeEdgeCount) edgeEdge(current, pairs.firstEdge[p], pairs.secondEdge[p])
        }
        return apply(snapshot.reference, current, out)
    }

    /** The boxes that primitives of [corners] vertices each stay inside during this move, and the furthest any corner moves. */
    private fun bounds(x: DoubleArray, primitives: IntArray, corners: Int, boxes: DoubleArray, moves: DoubleArray) {
        for (p in 0 until primitives.size / corners) {
            var moved = 0.0
            var scale = 1.0
            var extent = 0.0
            for (axis in 0 until 3) {
                var low = Double.POSITIVE_INFINITY
                var high = Double.NEGATIVE_INFINITY
                for (corner in 0 until corners) {
                    val value = x[3 * primitives[corners * p + corner] + axis]
                    low = min(low, value)
                    high = max(high, value)
                }
                boxes[6 * p + axis] = low
                boxes[6 * p + 3 + axis] = high
                scale = max(scale, max(kotlin.math.abs(low), kotlin.math.abs(high)))
                extent = max(extent, high - low)
            }
            for (corner in 0 until corners) moved = max(moved, motion[primitives[corners * p + corner]])
            val grow = (moved + BOX_MARGINS * separator.margin(scale) + BOX_EXTENT * extent) * SLACK + BOX_SCALE * scale
            for (axis in 0 until 3) {
                boxes[6 * p + axis] -= grow
                boxes[6 * p + 3 + axis] += grow
            }
            moves[p] = moved
        }
    }

    private fun vertexFace(x: DoubleArray, vertex: Int, face: Int) {
        val v = 3 * vertex
        val box = 6 * face
        val still = motion[vertex] == 0.0 && faceMotion[face] == 0.0
        var apart = false
        for (axis in 0 until 3) {
            apart = apart || x[v + axis] - pad[vertex] > faceBoxes[box + 3 + axis] || x[v + axis] + pad[vertex] < faceBoxes[box + axis]
        }
        if (still || apart) return
        val a = mesh.faces[3 * face]
        val b = mesh.faces[3 * face + 1]
        val c = mesh.faces[3 * face + 2]
        margin = separator.marginOf(x, v, 3 * a, 3 * b, 3 * c)
        separator.vertexTriangle(x, v, 3 * a, 3 * b, 3 * c, margin)
        if (separator.gap <= 0.0) return
        val closing = max(-toward(vertex), 0.0)
        val opening = max(max(toward(a), toward(b)), max(toward(c), 0.0))
        divide(closing, opening)
        clip(x, vertex, 1.0)
        clip(x, a, -1.0)
        clip(x, b, -1.0)
        clip(x, c, -1.0)
    }

    private fun edgeEdge(x: DoubleArray, first: Int, second: Int) {
        val boxA = 6 * first
        val boxB = 6 * second
        val still = edgeMotion[first] == 0.0 && edgeMotion[second] == 0.0
        var apart = false
        for (axis in 0 until 3) {
            apart = apart || edgeBoxes[boxA + axis] > edgeBoxes[boxB + 3 + axis] || edgeBoxes[boxB + axis] > edgeBoxes[boxA + 3 + axis]
        }
        if (still || apart) return
        val a0 = mesh.edges[2 * first]
        val a1 = mesh.edges[2 * first + 1]
        val b0 = mesh.edges[2 * second]
        val b1 = mesh.edges[2 * second + 1]
        margin = separator.marginOf(x, 3 * a0, 3 * a1, 3 * b0, 3 * b1)
        separator.edgeEdge(x, 3 * a0, 3 * a1, 3 * b0, 3 * b1, margin)
        if (separator.gap <= 0.0) return
        val closing = max(max(-toward(a0), -toward(a1)), 0.0)
        val opening = max(max(toward(b0), toward(b1)), 0.0)
        divide(closing, opening)
        clip(x, a0, 1.0)
        clip(x, a1, 1.0)
        clip(x, b0, -1.0)
        clip(x, b1, -1.0)
    }

    /** How far [vertex] is proposed to move along the separator's direction. */
    private fun toward(vertex: Int): Double = separator.normal[0] * displacement[3 * vertex] +
        separator.normal[1] * displacement[3 * vertex + 1] + separator.normal[2] * displacement[3 * vertex + 2]

    /**
     * Places the dividing plane in the gap the separator found: nearer the side that approaches more slowly, and never
     * closer than a twentieth of the gap, or the margin, to either side.
     */
    private fun divide(closing: Double, opening: Double) {
        divided++
        val gap = separator.gap
        var ratio = 0.5
        if (gap >= 2.0 * margin) {
            if (closing + opening > 0.0) ratio = opening / (closing + opening)
            val least = max(LEAST_SHARE, margin / gap)
            ratio = ratio.coerceIn(least, 1.0 - least)
        }
        for (axis in 0 until 3) {
            normal[axis] = separator.normal[axis]
            plane[axis] = separator.support[axis] + ratio * gap * separator.normal[axis]
        }
    }

    /** Limits the move of [vertex], which lies on the side of the plane that [side] times the normal points to. */
    private fun clip(x: DoubleArray, vertex: Int, side: Double) {
        val v = 3 * vertex
        var height = -margin
        var change = 0.0
        for (axis in 0 until 3) {
            height += side * normal[axis] * (x[v + axis] - plane[axis])
            change += side * normal[axis] * displacement[v + axis]
        }
        val after = height + change
        val share = when {
            // Already inside the margin: it may move away or along the plane, and not closer.
            height < 0.0 -> if (after >= height) 1.0 else 0.0
            after >= 0.0 -> 1.0
            else -> (height / (height - after) * gamma).coerceIn(0.0, 1.0)
        }
        if (share < fractions[vertex]) fractions[vertex] = share
    }

    /** Takes each vertex its allowed share of the way, and no further than [radius] from [reference]. */
    private fun apply(reference: DoubleArray, current: DoubleArray, out: DoubleArray): Boolean {
        var refresh = false
        val edge = radius * (1.0 - EDGE_SHARE)
        for (v in 0 until mesh.vertexCount) {
            val i = 3 * v
            val dx = displacement[i] * fractions[v]
            val dy = displacement[i + 1] * fractions[v]
            val dz = displacement[i + 2] * fractions[v]
            val ox = current[i] - reference[i]
            val oy = current[i + 1] - reference[i + 1]
            val oz = current[i + 2] - reference[i + 2]
            val a = dx * dx + dy * dy + dz * dz
            var budget = 1.0
            val ex = ox + dx
            val ey = oy + dy
            val ez = oz + dz
            if (a > 0.0 && sqrt(ex * ex + ey * ey + ez * ez) > radius) {
                // Where the move leaves the sphere of the snapshot: the stable root of a quadratic.
                val b = 2.0 * (ox * dx + oy * dy + oz * dz)
                val c = ox * ox + oy * oy + oz * oz - radius * radius
                val root = sqrt(max(b * b - 4.0 * a * c, 0.0))
                budget = (if (b >= 0.0) -2.0 * c / max(b + root, TINY) else (-b + root) / max(2.0 * a, TINY)).coerceIn(0.0, 1.0)
            }
            val px = current[i] + dx * budget
            val py = current[i + 1] + dy * budget
            val pz = current[i + 2] + dz * budget
            out[i] = px
            out[i + 1] = py
            out[i + 2] = pz
            val fx = px - reference[i]
            val fy = py - reference[i + 1]
            val fz = pz - reference[i + 2]
            refresh = refresh || budget < 1.0 || sqrt(fx * fx + fy * fy + fz * fz) >= edge
        }
        return refresh
    }

    private companion object {
        /** A dividing plane keeps at least this share of the gap on each side. */
        const val LEAST_SHARE = 0.05

        /** Room for that least share when boxes are compared: 1 / (1 - 0.05), rounded up as in the reference. */
        const val SLACK = 1.0 / 0.94

        /** A box is grown by this many margins, this share of its size and this share of its coordinates. */
        const val BOX_MARGINS = 24.0
        const val BOX_EXTENT = 0.01
        const val BOX_SCALE = 1e-5

        /** A vertex this close to the edge of the snapshot's region, as a share of the radius, asks for a new search. */
        const val EDGE_SHARE = 1e-6
        const val TINY = 1e-30
    }
}
