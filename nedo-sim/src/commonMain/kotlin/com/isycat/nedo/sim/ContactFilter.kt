package com.isycat.nedo.sim

/**
 * Which pairs of cloth primitives are too close in the mesh to count as contact: a vertex and a triangle, or two edges,
 * that lie within a few edges of each other touch all the time, and pushing them apart would crumple the cloth.
 *
 * A vertex and a triangle are left out when a vertex of the triangle is within `rings - 1` edges of the vertex. Two edges
 * are left out when an end of one is within `rings - 1` edges of an end of the other. Vertices that a stitch pulls
 * together count as one vertex, and a vertex stitched onto the middle of an edge counts as part of that edge, so that a
 * closing seam is not pushed open. Follows `contact_filter_keys` and `stitch_contact_filter_keys` of the NeDO reference.
 *
 * Building costs O(V d^(rings-1) log V) for V vertices of degree d. A query costs O(log d).
 */
public class ContactFilter private constructor(
    /** The vertex that stands for each vertex: itself, or the one a seam stitch merges it with. */
    public val group: IntArray,
    /** For each vertex that stands for a group, the groups within `rings - 1` edges of it, itself included, ascending. */
    public val near: IntRows,
    /** For each triangle, the groups it stands for: its corners' and whatever is stitched onto the middle of its sides. */
    public val faceMembers: IntRows,
    /** For each edge, the groups it stands for: its ends' and whatever is stitched onto its middle. */
    public val edgeMembers: IntRows,
) {
    /** Whether contact between cloth vertex [vertex] and cloth triangle [face] is left out. */
    public fun skipsVertexFace(vertex: Int, face: Int): Boolean {
        val row = group[vertex]
        for (i in faceMembers.start[face] until faceMembers.start[face + 1]) {
            if (near.contains(row, faceMembers.items[i])) return true
        }
        return false
    }

    /** Whether contact between the cloth edges [first] and [second] is left out. */
    public fun skipsEdgeEdge(first: Int, second: Int): Boolean {
        for (i in edgeMembers.start[first] until edgeMembers.start[first + 1]) {
            val row = edgeMembers.items[i]
            for (j in edgeMembers.start[second] until edgeMembers.start[second + 1]) {
                if (near.contains(row, edgeMembers.items[j])) return true
            }
        }
        return false
    }

    public companion object {
        /**
         * The filter for the cloth [topology].
         *
         * @param rings how far apart in the mesh two primitives must be to touch: 2 leaves out direct neighbours.
         */
        public fun of(topology: Topology, rings: Int, stitches: Stitches = Stitches.NONE): ContactFilter {
            require(rings >= 1) { "rings counts from 1, which leaves out only primitives that share a vertex" }
            val builder = Builder(topology, stitches)
            return ContactFilter(builder.group, builder.near(rings - 1), builder.faceMembers(), builder.edgeMembers())
        }
    }

    private class Builder(private val topology: Topology, stitches: Stitches) {
        /** The vertex that stands for each vertex: itself, or the one a seam stitch merges it with. */
        val group = IntArray(topology.vertexCount) { it }

        /** For an edge between two groups, the groups stitched onto its middle. */
        private val inserted = HashMap<Long, MutableList<Int>>()

        init {
            for (s in 0 until stitches.count) {
                val ratio = stitches.ratio[s]
                if (ratio == 0.0) unite(stitches.indices[3 * s], stitches.indices[3 * s + 1])
                if (ratio == 1.0) unite(stitches.indices[3 * s], stitches.indices[3 * s + 2])
            }
            for (v in group.indices) group[v] = find(v)
            for (s in 0 until stitches.count) {
                if (stitches.ratio[s] <= 0.0 || stitches.ratio[s] >= 1.0) continue
                val key = key(group[stitches.indices[3 * s + 1]], group[stitches.indices[3 * s + 2]])
                inserted.getOrPut(key) { ArrayList() }.add(group[stitches.indices[3 * s]])
            }
        }

        private fun find(v: Int): Int {
            var root = v
            while (group[root] != root) root = group[root]
            var walk = v
            while (group[walk] != root) {
                val next = group[walk]
                group[walk] = root
                walk = next
            }
            return root
        }

        private fun unite(a: Int, b: Int) {
            val rootA = find(a)
            val rootB = find(b)
            if (rootA != rootB) group[maxOf(rootA, rootB)] = minOf(rootA, rootB)
        }

        private fun key(a: Int, b: Int): Long = minOf(a, b).toLong() shl 32 or maxOf(a, b).toLong()

        /** The groups that edge a-b stands for: its ends and whatever is stitched onto its middle. */
        private fun members(a: Int, b: Int, rows: IntArrayBuilder, items: IntArrayBuilder, row: Int) {
            rows.add(row)
            items.add(group[a])
            rows.add(row)
            items.add(group[b])
            inserted[key(group[a], group[b])]?.forEach {
                rows.add(row)
                items.add(it)
            }
        }

        fun edgeMembers(): IntRows {
            val rows = IntArrayBuilder()
            val items = IntArrayBuilder()
            for (e in 0 until topology.edgeCount) members(topology.edges[2 * e], topology.edges[2 * e + 1], rows, items, e)
            return IntRows.of(topology.edgeCount, rows, items)
        }

        fun faceMembers(): IntRows {
            val rows = IntArrayBuilder()
            val items = IntArrayBuilder()
            for (f in 0 until topology.faceCount) {
                for (corner in 0 until 3) {
                    members(topology.faces[3 * f + corner], topology.faces[3 * f + (corner + 1) % 3], rows, items, f)
                }
            }
            return IntRows.of(topology.faceCount, rows, items)
        }

        /** For each group, the groups within [hops] edges of it, itself included. */
        fun near(hops: Int): IntRows {
            val edges = edgeMembers()
            val rows = IntArrayBuilder()
            val items = IntArrayBuilder()
            for (e in 0 until topology.edgeCount) {
                for (i in edges.start[e] until edges.start[e + 1]) {
                    for (j in edges.start[e] until edges.start[e + 1]) {
                        rows.add(edges.items[i])
                        items.add(edges.items[j])
                    }
                }
            }
            for (v in group.indices) {
                rows.add(v)
                items.add(v)
            }
            val adjacent = IntRows.of(group.size, rows, items)
            var near = IntRows.neighbours(group.size, IntArray(0))
            repeat(hops) { near = widened(near, adjacent) }
            return near
        }

        /** Every row of [near], with the neighbours of each of its entries added. */
        private fun widened(near: IntRows, adjacent: IntRows): IntRows {
            val rows = IntArrayBuilder()
            val items = IntArrayBuilder()
            for (v in group.indices) {
                for (i in near.start[v] until near.start[v + 1]) {
                    val via = near.items[i]
                    for (j in adjacent.start[via] until adjacent.start[via + 1]) {
                        rows.add(v)
                        items.add(adjacent.items[j])
                    }
                }
            }
            return IntRows.of(group.size, rows, items)
        }
    }
}
