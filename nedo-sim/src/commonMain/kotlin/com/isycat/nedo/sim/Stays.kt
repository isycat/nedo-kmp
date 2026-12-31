package com.isycat.nedo.sim

import kotlin.math.max

/**
 * Stays: what keeps cloth from going off along a line, while leaving it free across the line and back along it. They
 * are hands holding up a piece of cloth: it can not slide down, and may rise.
 *
 * The vertices are stayed in groups. What a stay holds is where its group is on the whole: the mean, by [weight], of
 * how far each of its vertices has gone along its own [axis] from its [height]. Once that is forward along the axes,
 * the group is pulled back by a force shared among its vertices by weight, as a weight is carried: harder the
 * further the group has gone, up to its [reach], and from there on as hard as its [limit] and no harder. A group that
 * has gone backward is not pulled at all. Within the group the cloth moves as it likes, so a seam can draw cloth
 * under the body while the rest stays where it is.
 *
 * @property axis the unit direction each vertex is kept from going along, three numbers per vertex.
 * @property height where along its axis each vertex was put: the axis's product with that place, m.
 * @property weight each vertex's share of its group. A group's weights add up to one.
 * @property group the number of the group each vertex is in, from zero.
 * @property limit the hardest each group is pulled, N.
 * @property reach how far each group has gone when it is pulled its hardest, m.
 */
public class Stays(
    public val axis: DoubleArray,
    public val height: DoubleArray,
    public val weight: DoubleArray,
    public val group: IntArray,
    public val limit: DoubleArray,
    public val reach: DoubleArray,
) {
    public val count: Int get() = height.size

    /** How many groups there are. */
    public val groups: Int get() = limit.size

    private val gone = DoubleArray(limit.size)

    init {
        require(axis.size == 3 * count && weight.size == count && group.size == count && reach.size == groups)
        require(group.all { it in 0 until groups }) { "a vertex is in a group that has no limit" }
        require(reach.all { it > 0.0 }) { "a stay needs a distance over which it comes to pull its hardest" }
    }

    /** Works out how far each group has gone, with the cloth at [x]. */
    private fun measure(x: DoubleArray) {
        gone.fill(0.0)
        for (v in 0 until count) {
            val along = axis[3 * v] * x[3 * v] + axis[3 * v + 1] * x[3 * v + 1] + axis[3 * v + 2] * x[3 * v + 2]
            gone[group[v]] += weight[v] * (along - height[v])
        }
    }

    /**
     * The energy the stays store with the cloth at [x], in joules, adding its derivative to [gradient] when that is
     * given. Past [reach] the energy goes on in a straight line, as a stitch's does past its limit.
     */
    public fun energy(x: DoubleArray, gradient: DoubleArray?): Double {
        if (count == 0) return 0.0
        measure(x)
        if (gradient != null) {
            for (v in 0 until count) {
                val g = group[v]
                val pull = limit[g] * (gone[g] / reach[g]).coerceIn(0.0, 1.0) * weight[v]
                for (c in 0 until 3) gradient[3 * v + c] += pull * axis[3 * v + c]
            }
        }
        return (0 until groups).sumOf {
            val far = max(gone[it], 0.0)
            limit[it] * if (far <= reach[it]) 0.5 * far * far / reach[it] else far - 0.5 * reach[it]
        }
    }

    /** Adds to [out] how stiffly each vertex is stayed at [x], N/m: nothing once its group is pulled its hardest. */
    public fun stiffness(x: DoubleArray, out: DoubleArray) {
        if (count == 0) return
        measure(x)
        for (v in 0 until count) {
            val g = group[v]
            if (gone[g] > 0.0 && gone[g] < reach[g]) out[v] += limit[g] / reach[g] * weight[v] * weight[v]
        }
    }

    public companion object {
        public val NONE: Stays = Stays(DoubleArray(0), DoubleArray(0), DoubleArray(0), IntArray(0), DoubleArray(0), DoubleArray(0))
    }
}
