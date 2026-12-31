package com.isycat.nedo.sim

/**
 * The connectivity of a triangle mesh: its unique edges, and its hinges, the pairs of triangles that share an edge.
 *
 * Building it costs O(F) in the number of faces F: half-edges are grouped by vertex and each group is a handful.
 *
 * @property faces three vertex indices per triangle.
 * @property edges two vertex indices per edge, the lower first, in ascending order of (lower, higher).
 * @property hinges four vertex indices per hinge: the two vertices opposite the shared edge, then the shared edge.
 * The edge runs along the winding of the first triangle, so a signed fold angle means the same on every hinge of a
 * consistently wound mesh.
 * @property hingeEdge the index into [edges] of each hinge's shared edge.
 */
public class Topology private constructor(
    public val vertexCount: Int,
    public val faces: IntArray,
    public val edges: IntArray,
    public val hinges: IntArray,
    public val hingeEdge: IntArray,
) {
    public val faceCount: Int get() = faces.size / 3
    public val edgeCount: Int get() = edges.size / 2
    public val hingeCount: Int get() = hinges.size / 4

    public companion object {
        /** @throws IllegalArgumentException when an edge belongs to more than two triangles, which cloth cannot do. */
        public fun of(vertexCount: Int, faces: IntArray): Topology {
            require(faces.size % 3 == 0) { "faces holds three indices per triangle" }
            val builder = Builder(vertexCount, faces)
            for (v in 0 until vertexCount) builder.edgesFrom(v)
            return Topology(vertexCount, faces.copyOf(), builder.edges.toArray(), builder.hinges.toArray(), builder.hingeEdge.toArray())
        }
    }

    /** Half-edges grouped by their lower vertex, then ordered by the higher one inside each small group. */
    private class Builder(vertexCount: Int, private val faces: IntArray) {
        val edges = IntArrayBuilder()
        val hinges = IntArrayBuilder()
        val hingeEdge = IntArrayBuilder()
        private val start = IntArray(vertexCount + 1)
        private val halfEdges = IntArray(faces.size)

        init {
            for (h in faces.indices) {
                val a = faces[h]
                val b = faces[next(h)]
                require(a in 0 until vertexCount && b in 0 until vertexCount) { "face ${h / 3} names a vertex that does not exist" }
                require(a != b) { "face ${h / 3} uses vertex $a twice" }
                start[minOf(a, b) + 1]++
            }
            for (v in 0 until vertexCount) start[v + 1] += start[v]
            val fill = start.copyOf(vertexCount)
            for (h in faces.indices) halfEdges[fill[minOf(faces[h], faces[next(h)])]++] = h
        }

        /** The half-edge after [h] around its triangle. */
        private fun next(h: Int): Int = h - h % 3 + (h % 3 + 1) % 3

        private fun higher(h: Int): Int = maxOf(faces[h], faces[next(h)])

        /** Adds the edges whose lower vertex is [v], and the hinges on them. */
        fun edgesFrom(v: Int) {
            val from = start[v]
            val to = start[v + 1]
            for (i in from + 1 until to) {
                val item = halfEdges[i]
                var j = i - 1
                while (j >= from && higher(halfEdges[j]) > higher(item)) {
                    halfEdges[j + 1] = halfEdges[j]
                    j--
                }
                halfEdges[j + 1] = item
            }
            var i = from
            while (i < to) {
                val other = higher(halfEdges[i])
                var end = i + 1
                while (end < to && higher(halfEdges[end]) == other) end++
                require(end - i <= 2) { "the edge $v-$other belongs to more than two triangles" }
                if (end - i == 2) hinge(halfEdges[i], halfEdges[i + 1])
                edges.add(v)
                edges.add(other)
                i = end
            }
        }

        private fun hinge(first: Int, second: Int) {
            hinges.add(faces[next(next(first))])
            hinges.add(faces[next(next(second))])
            hinges.add(faces[first])
            hinges.add(faces[next(first)])
            hingeEdge.add(edges.size / 2)
        }
    }
}

/** A growing array of integers, for results whose size is known only once they are built. */
internal class IntArrayBuilder(capacity: Int = 16) {
    private var items = IntArray(capacity)
    var size: Int = 0
        private set

    fun add(value: Int) {
        if (size == items.size) items = items.copyOf(maxOf(16, size * 2))
        items[size++] = value
    }

    operator fun get(index: Int): Int = items[index]

    fun clear() {
        size = 0
    }

    fun toArray(): IntArray = items.copyOf(size)
}

/**
 * Rows of integers of different lengths, stored end to end: row r is `items[start[r] until start[r + 1]]`.
 */
public class IntRows internal constructor(public val start: IntArray, public val items: IntArray) {
    public val rowCount: Int get() = start.size - 1

    /** Whether the ascending row [row] holds [value]. O(log n) in the length of the row. */
    public fun contains(row: Int, value: Int): Boolean {
        var low = start[row]
        var high = start[row + 1] - 1
        while (low <= high) {
            val mid = (low + high) ushr 1
            val item = items[mid]
            if (item == value) return true
            if (item < value) low = mid + 1 else high = mid - 1
        }
        return false
    }

    internal companion object {
        /** Rows from (row, item) pairs given as two parallel arrays. Each row comes out ascending and without repeats. */
        fun of(rowCount: Int, rows: IntArrayBuilder, items: IntArrayBuilder): IntRows {
            val keys = LongArray(rows.size) { rows[it].toLong() shl 32 or items[it].toLong() }
            keys.sort()
            val start = IntArray(rowCount + 1)
            val out = IntArrayBuilder(keys.size)
            var previous = -1L
            for (key in keys) {
                if (key == previous) continue
                previous = key
                start[(key ushr 32).toInt() + 1]++
                out.add(key.toInt())
            }
            for (r in 0 until rowCount) start[r + 1] += start[r]
            return IntRows(start, out.toArray())
        }

        /** For each vertex, itself and the vertices it shares one of [edges] with. Edges are two indices each. */
        fun neighbours(vertexCount: Int, edges: IntArray): IntRows {
            val rows = IntArrayBuilder(edges.size + vertexCount)
            val items = IntArrayBuilder(edges.size + vertexCount)
            for (e in 0 until edges.size / 2) {
                rows.add(edges[2 * e])
                items.add(edges[2 * e + 1])
                rows.add(edges[2 * e + 1])
                items.add(edges[2 * e])
            }
            for (v in 0 until vertexCount) {
                rows.add(v)
                items.add(v)
            }
            return of(vertexCount, rows, items)
        }
    }
}
