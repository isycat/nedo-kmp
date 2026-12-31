package com.isycat.nedo.sim

/**
 * An order for a mesh's vertices and triangles that keeps what is near in space near in memory, so that a GPU finds
 * the neighbours of what it has just read already at hand: the vertices along a Morton curve through their rest
 * places, and the triangles by their first vertex in that order. As `morton_mesh_permutation` of the NeDO reference
 * (`nedo/collision/topology.py`, Apache 2.0, see third-party/nedo). Costs O(N log N).
 *
 * @property vertices for each place in the new order, the vertex that goes there.
 * @property places for each vertex, its place in the new order.
 * @property faces the triangles in their new order, by the vertices' new places.
 */
public class MeshOrder private constructor(public val vertices: IntArray, public val places: IntArray, public val faces: IntArray) {
    /** [values], three for each vertex, in the new order. */
    public fun arrange(values: DoubleArray): DoubleArray = DoubleArray(values.size) { values[3 * vertices[it / 3] + it % 3] }

    /** [values], three for each vertex in the new order, back in the first. */
    public fun restore(values: DoubleArray): DoubleArray = DoubleArray(values.size) { values[3 * places[it / 3] + it % 3] }

    public companion object {
        /** The order for a mesh with its vertices at [rest], three coordinates each, and three vertices a face. */
        public fun of(rest: DoubleArray, faces: IntArray): MeshOrder {
            val count = rest.size / 3
            val low = DoubleArray(3) { axis -> (0 until count).minOf { rest[3 * it + axis] } }
            val span = DoubleArray(3) { axis -> maxOf((0 until count).maxOf { rest[3 * it + axis] } - low[axis], LEAST_SPAN) }
            val codes = IntArray(count) { v ->
                (0 until 3).fold(0) { code, axis ->
                    code or (spread(((rest[3 * v + axis] - low[axis]) / span[axis] * SIDE).toInt().coerceIn(0, SIDE)) shl axis)
                }
            }
            val vertices = (0 until count).sortedBy { codes[it] }.toIntArray()
            val places = IntArray(count)
            for ((place, v) in vertices.withIndex()) places[v] = place
            val order = (0 until faces.size / 3).sortedBy { f -> (0 until 3).minOf { places[faces[3 * f + it]] } }
            return MeshOrder(vertices, places, IntArray(faces.size) { places[faces[3 * order[it / 3] + it % 3]] })
        }

        /** The ten low bits of [n] with two empty ones after each. */
        private fun spread(n: Int): Int {
            var bits = n
            bits = (bits or (bits shl 16)) and 0x030000FF
            bits = (bits or (bits shl 8)) and 0x0300F00F
            bits = (bits or (bits shl 4)) and 0x030C30C3
            return (bits or (bits shl 2)) and 0x09249249
        }

        private const val SIDE = 1023
        private const val LEAST_SPAN = 1e-6
    }
}
