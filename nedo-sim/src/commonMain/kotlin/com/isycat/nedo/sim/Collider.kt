package com.isycat.nedo.sim

import kotlin.math.acos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * A triangle mesh the cloth collides with and never moves, such as a body. It may move between steps: [next] is where
 * it is going during the step being solved, and [current] where it was at the step's start.
 *
 * The mesh should be closed, so that it has an inside, and its triangles must face out of it: counter-clockwise seen
 * from outside. A closed part that faces inward is refused, because it would pull cloth into itself. Each connected
 * part pushes cloth away by itself, so cloth between an arm and the torso feels both.
 *
 * Whether a vertex is inside is told by the nearest surface alone, on purpose. The NeDO reference counts how many
 * surfaces a ray from the vertex crosses instead, which differs only where a part passes through itself: there it takes
 * cloth lying on one surface for being inside the other, turns the push around and holds the cloth in the fold. Here the
 * cloth is pushed off the surface it lies on and slides out. In the reference's two-layers scene that is
 * three vertices late in the run, enough for the rest of its cloth to hang some millimetres lower.
 *
 * @property current three coordinates per vertex.
 * @property next three coordinates per vertex. Change it with [moveTo].
 */
public class Collider(positions: DoubleArray, faces: IntArray) {
    public val topology: Topology = Topology.of(positions.size / 3, faces)
    public val current: DoubleArray = positions.copyOf()
    public val next: DoubleArray = positions.copyOf()

    /** The connected part each vertex belongs to, numbered from zero, and how many parts there are. */
    public val partOf: IntArray = IntArray(topology.vertexCount) { it }
    public val parts: Int

    private val faceEdges = IntArray(3 * topology.faceCount)
    private val faceNormals = DoubleArray(3 * topology.faceCount)
    private val vertexNormals = DoubleArray(3 * topology.vertexCount)
    private val edgeNormals = DoubleArray(3 * topology.edgeCount)
    private val grid = BoxGrid()
    private val boxes = DoubleArray(6 * topology.faceCount)
    private val closest = Closest(0.0)
    private var reach = -1.0
    private var best = DoubleArray(0)

    init {
        for (e in 0 until topology.edgeCount) {
            val a = root(topology.edges[2 * e])
            val b = root(topology.edges[2 * e + 1])
            if (a != b) partOf[max(a, b)] = min(a, b)
        }
        var count = 0
        val number = IntArray(topology.vertexCount) { -1 }
        // Every root is looked up before any vertex is renumbered: a part's number is not a vertex to follow.
        val roots = IntArray(topology.vertexCount) { root(it) }
        for (r in roots) if (number[r] < 0) number[r] = count++
        for (v in 0 until topology.vertexCount) partOf[v] = number[roots[v]]
        parts = count
        val edgeOf = HashMap<Long, Int>()
        for (e in 0 until topology.edgeCount) edgeOf[key(topology.edges[2 * e], topology.edges[2 * e + 1])] = e
        for (h in faces.indices) faceEdges[h] = edgeOf.getValue(key(faces[h], faces[h - h % 3 + (h % 3 + 1) % 3]))
        requireFacingOut(positions)
    }

    /**
     * Checks that every closed part encloses a positive volume, which it does only when its triangles face out of it.
     * A part with an open edge has no inside to tell, and is let through.
     */
    private fun requireFacingOut(x: DoubleArray) {
        val open = BooleanArray(parts)
        val shared = BooleanArray(topology.edgeCount)
        for (h in 0 until topology.hingeCount) shared[topology.hingeEdge[h]] = true
        for (e in 0 until topology.edgeCount) if (!shared[e]) open[partOf[topology.edges[2 * e]]] = true
        val volume = DoubleArray(parts)
        for (f in 0 until topology.faceCount) {
            // The volume between the triangle and the origin, which over a closed surface adds up to what it encloses.
            val a = 3 * topology.faces[3 * f]
            val b = 3 * topology.faces[3 * f + 1]
            val c = 3 * topology.faces[3 * f + 2]
            volume[partOf[topology.faces[3 * f]]] += (
                x[a] * (x[b + 1] * x[c + 2] - x[b + 2] * x[c + 1]) +
                    x[a + 1] * (x[b + 2] * x[c] - x[b] * x[c + 2]) +
                    x[a + 2] * (x[b] * x[c + 1] - x[b + 1] * x[c])
                ) / SIX
        }
        for (part in 0 until parts) {
            require(open[part] || volume[part] > 0.0) {
                "Part $part of the collider is inside out: it encloses ${volume[part]} m³. " +
                    "Its triangles must be wound counter-clockwise seen from outside, so that they face out of it."
            }
        }
    }

    private fun root(v: Int): Int {
        var r = v
        while (partOf[r] != r) r = partOf[r]
        return r
    }

    private fun key(a: Int, b: Int): Long = min(a, b).toLong() shl 32 or max(a, b).toLong()

    /** Sets where the collider goes during the next step. */
    public fun moveTo(positions: DoubleArray) {
        require(positions.size == next.size) { "the collider has ${next.size / 3} vertices, not ${positions.size / 3}" }
        positions.copyInto(next)
        reach = -1.0
    }

    /** Sets where the collider was when the next step begins, and where it goes during it. */
    public fun moveTo(from: DoubleArray, to: DoubleArray) {
        require(from.size == current.size) { "the collider has ${current.size / 3} vertices, not ${from.size / 3}" }
        from.copyInto(current)
        moveTo(to)
    }

    /** How far the vertex that goes furthest during the next step goes, m. */
    public fun stride(): Double {
        var furthest = 0.0
        for (v in 0 until topology.vertexCount) {
            var squared = 0.0
            for (i in 3 * v until 3 * v + 3) squared += (next[i] - current[i]) * (next[i] - current[i])
            furthest = max(furthest, squared)
        }
        return sqrt(furthest)
    }

    /**
     * For each of the first `planes.vertexCount` vertices of [x], finds the nearest point of each part of the collider
     * no further than [maxDistance] away, and writes it to [planes] as a plane facing out of the collider. A part that
     * is further away gives a plane the vertex is far in front of.
     *
     * Costs O(V k) for V vertices with k collider triangles within [maxDistance] of each, after an O(F) sort of the
     * collider's F triangles whenever it has moved.
     */
    public fun planes(x: DoubleArray, planes: BodyPlanes, maxDistance: Double) {
        require(planes.parts == parts) { "the collider has $parts parts, and the planes hold ${planes.parts} per vertex" }
        if (reach != maxDistance) prepare(maxDistance)
        if (best.size != parts) best = DoubleArray(parts)
        for (v in 0 until planes.vertexCount) {
            val p = 3 * v
            for (part in 0 until parts) {
                val at = 3 * (v * parts + part)
                planes.points[at] = x[p]
                planes.points[at + 1] = x[p + 1] - FAR
                planes.points[at + 2] = x[p + 2]
                planes.normals[at] = 0.0
                planes.normals[at + 1] = 1.0
                planes.normals[at + 2] = 0.0
                planes.displacement.fill(0.0, at, at + 3)
            }
            best.fill(maxDistance * maxDistance)
            val cell = grid.cellOf(x[p], x[p + 1], x[p + 2])
            for (i in grid.start[cell] until grid.start[cell + 1]) nearer(x, v, grid.items[i], planes)
        }
    }

    /** Takes the plane of triangle [face] for vertex [v] when it is the nearest of its part so far. */
    private fun nearer(x: DoubleArray, v: Int, face: Int, planes: BodyPlanes) {
        val p = 3 * v
        val a = topology.faces[3 * face]
        val b = topology.faces[3 * face + 1]
        val c = topology.faces[3 * face + 2]
        closest.from(x, p).onTriangle(next, 3 * a, 3 * b, 3 * c)
        val out = closest.out
        val dx = x[p] - out[0]
        val dy = x[p + 1] - out[1]
        val dz = x[p + 2] - out[2]
        val squared = dx * dx + dy * dy + dz * dz
        val part = partOf[a]
        if (squared >= best[part]) return
        best[part] = squared
        val at = 3 * (v * parts + part)
        val outward = outward(face, out[3], out[4], out[5])
        val distance = sqrt(squared)
        // Outside, the plane faces the vertex. Inside, it faces away, so that the vertex is pushed back out.
        val side = if (dx * outward[0] + dy * outward[1] + dz * outward[2] >= 0.0) 1.0 else -1.0
        for (axis in 0 until 3) {
            planes.points[at + axis] = out[axis]
            planes.normals[at + axis] =
                if (distance > TOUCHING) side * (x[p + axis] - out[axis]) / distance else faceNormals[3 * face + axis]
            planes.displacement[at + axis] = out[3] * (next[3 * a + axis] - current[3 * a + axis]) +
                out[4] * (next[3 * b + axis] - current[3 * b + axis]) + out[5] * (next[3 * c + axis] - current[3 * c + axis])
        }
    }

    private val outward = DoubleArray(3)

    /**
     * The outward direction at the point of [face] with barycentric weights [u], [v], [w]: the triangle's normal inside
     * it, and the angle-weighted normal of the edge or vertex the point lies on, which tells inside from outside
     * correctly where a plain triangle normal does not.
     */
    private fun outward(face: Int, u: Double, v: Double, w: Double): DoubleArray {
        val onA = u > 0.0
        val onB = v > 0.0
        val onC = w > 0.0
        val corners = (if (onA) 1 else 0) + (if (onB) 1 else 0) + (if (onC) 1 else 0)
        val (source, at) = when {
            corners == 3 -> faceNormals to 3 * face
            corners == 1 -> vertexNormals to 3 * topology.faces[
                3 * face + if (onA) {
                    0
                } else if (onB) {
                    1
                } else {
                    2
                },
            ]
            // The edge from corner k to corner k+1 is the one whose two ends both carry weight.
            else -> edgeNormals to 3 * faceEdges[
                3 * face + if (!onC) {
                    0
                } else if (!onA) {
                    1
                } else {
                    2
                },
            ]
        }
        for (axis in 0 until 3) outward[axis] = source[at + axis]
        return outward
    }

    /** Sorts the triangles of the pose [next] into a grid and works out the outward directions. */
    private fun prepare(maxDistance: Double) {
        reach = maxDistance
        vertexNormals.fill(0.0)
        edgeNormals.fill(0.0)
        val faces = topology.faces
        for (f in 0 until topology.faceCount) {
            for (axis in 0 until 3) {
                val a = next[3 * faces[3 * f] + axis]
                val b = next[3 * faces[3 * f + 1] + axis]
                val c = next[3 * faces[3 * f + 2] + axis]
                boxes[6 * f + axis] = min(a, min(b, c)) - maxDistance
                boxes[6 * f + 3 + axis] = max(a, max(b, c)) + maxDistance
            }
            normalOf(f)
            for (corner in 0 until 3) {
                val angle = angleAt(faces[3 * f + corner], faces[3 * f + (corner + 1) % 3], faces[3 * f + (corner + 2) % 3])
                for (axis in 0 until 3) {
                    vertexNormals[3 * faces[3 * f + corner] + axis] += angle * faceNormals[3 * f + axis]
                    edgeNormals[3 * faceEdges[3 * f + corner] + axis] += faceNormals[3 * f + axis]
                }
            }
        }
        grid.frame(next, topology.vertexCount, maxDistance, CELLS_PER_FACE * topology.faceCount + MIN_CELLS)
        grid.fill(topology.faceCount, boxes)
    }

    private fun normalOf(face: Int) {
        val a = 3 * topology.faces[3 * face]
        val b = 3 * topology.faces[3 * face + 1]
        val c = 3 * topology.faces[3 * face + 2]
        val ux = next[b] - next[a]
        val uy = next[b + 1] - next[a + 1]
        val uz = next[b + 2] - next[a + 2]
        val vx = next[c] - next[a]
        val vy = next[c + 1] - next[a + 1]
        val vz = next[c + 2] - next[a + 2]
        val nx = uy * vz - uz * vy
        val ny = uz * vx - ux * vz
        val nz = ux * vy - uy * vx
        val length = sqrt(nx * nx + ny * ny + nz * nz)
        val scale = if (length > 0.0) 1.0 / length else 0.0
        faceNormals[3 * face] = nx * scale
        faceNormals[3 * face + 1] = ny * scale
        faceNormals[3 * face + 2] = nz * scale
    }

    /** The angle of the triangle's corner at vertex [at], between its sides to [b] and [c]. */
    private fun angleAt(at: Int, b: Int, c: Int): Double {
        var dot = 0.0
        var lengthB = 0.0
        var lengthC = 0.0
        for (axis in 0 until 3) {
            val u = next[3 * b + axis] - next[3 * at + axis]
            val v = next[3 * c + axis] - next[3 * at + axis]
            dot += u * v
            lengthB += u * u
            lengthC += v * v
        }
        val scale = sqrt(lengthB * lengthC)
        return if (scale > 0.0) acos((dot / scale).coerceIn(-1.0, 1.0)) else 0.0
    }

    private companion object {
        /** A part with nothing in reach gives a plane this far below the vertex, m, as in the reference. */
        const val FAR = 1e8

        /** Closer than this, m, a vertex lies on the collider and takes the triangle's own normal. */
        const val TOUCHING = 1e-7
        const val CELLS_PER_FACE = 4

        /** A tetrahedron holds a sixth of the box its three edges span. */
        const val SIX = 6.0
        const val MIN_CELLS = 64
    }
}
