package com.isycat.nedo.sim

import kotlin.math.sqrt

/**
 * How far cloth is from rest.
 *
 * @property force the largest leftover force on any patch of cloth, as a multiple of what the rule allows that patch.
 * @property speed the largest speed of any vertex, as a multiple of what the rule allows.
 */
public class Rest(public val force: Double, public val speed: Double) {
    /**
     * Whether the cloth is at rest: what is left could not move it by a distance anyone would see. Leftover force
     * and leftover speed each move it further, so the two shares are added.
     */
    public val settled: Boolean get() = force + speed <= 1.0
}

/**
 * The rule that says when cloth is at rest. A solved time step is not rest: cloth in free fall solves every step.
 * Cloth is at rest when what is left over could no longer move any part of it by a distance that shows.
 *
 * The rule is derived, not tuned, and it is an estimate, not a bound: measured on a sheet hung by two corners, cloth
 * it calls settled goes on to move 1.1 times the visible distance. A leftover force F on a patch of weight W and width l swings it, like a flap
 * hanging from its edge, by about l F / W before its own weight stops it. Asking that this stay below the
 * smallest distance that shows, d, allows each patch a leftover force of W d / l. The rule is applied to single
 * vertices, where l is the width of the cloth one vertex stands for, and to patches four or more times larger at
 * each level up to the whole cloth, which catches a whole region sliding slowly while no single vertex stands out.
 * A vertex moving at speed v through its place of rest overshoots by v sqrt(L / g) for cloth of width L, so speeds
 * are allowed up to d sqrt(g / L).
 *
 * With gravity switched off, as while seams close, weights are still taken at [gravity].
 *
 * Building the patches costs O(N) for N vertices, and judging a state O(N) per level: O(N log N) at most.
 *
 * @param visible the smallest distance that shows, m. The host knows it: the size of a pixel at the cloth.
 * @param gravity m/s², for weights.
 */
public class RestRule(private val model: ClothModel, private val visible: Double, private val gravity: Double = 9.81) {
    private val area = DoubleArray(model.vertexCount)

    /** For each level, the patch each vertex belongs to. The first level is the vertices themselves. */
    private val levels = ArrayList<IntArray>()
    private val counts = ArrayList<Int>()
    private val speedAllowed: Double

    init {
        require(visible > 0.0) { "the smallest visible distance must be positive, and is $visible" }
        for (f in 0 until model.topology.faceCount) {
            for (k in 0 until 3) area[model.topology.faces[3 * f + k]] += model.faceArea[f] / 3
        }
        speedAllowed = visible * sqrt(gravity / sqrt(area.sum()))
        var patches = IntArray(model.vertexCount) { it }
        var count = model.vertexCount
        do {
            levels.add(patches)
            counts.add(count)
            val coarser = merged(patches, count)
            val shrank = coarser.second < count
            patches = coarser.first
            count = coarser.second
        } while (shrank)
    }

    /** How many levels of patches there are, from single vertices to whole connected pieces. */
    public val levelCount: Int get() = levels.size

    /**
     * The force a time step may leave on any vertex and still count as solved for this rule, N: its leftovers then
     * cannot be taken for unrest. It is what the rule allows the lightest vertex, over the square root of the number
     * of vertices: leftovers that all pull one way add up to n times this over a patch of n vertices, which the rule
     * allows the square root of n times one vertex's share.
     */
    public val solved: Double = (0 until model.vertexCount)
        .filter { !model.pinned[it] && area[it] > 0.0 }
        .minOf { model.mass[it] * gravity * visible / sqrt(area[it]) } / sqrt(model.vertexCount.toDouble())

    /** Joins each patch with the neighbours that no patch has taken yet. Returns the new patch of each vertex, and how many. */
    private fun merged(patches: IntArray, count: Int): Pair<IntArray, Int> {
        val start = IntArray(count + 1)
        for (p in patches) start[p + 1]++
        for (p in 0 until count) start[p + 1] += start[p]
        val members = IntArray(patches.size)
        val fill = start.copyOf()
        for ((v, p) in patches.withIndex()) members[fill[p]++] = v
        val taken = IntArray(count) { -1 }
        var next = 0
        val graph = model.graph
        for (p in 0 until count) {
            if (taken[p] >= 0) continue
            taken[p] = next
            for (m in start[p] until start[p + 1]) {
                val around = graph.start[members[m]] until graph.start[members[m] + 1]
                for (q in around.map { patches[graph.items[it]] }) if (taken[q] < 0) taken[q] = next
            }
            next++
        }
        return IntArray(patches.size) { taken[patches[it]] } to next
    }

    /**
     * Judges cloth with the unbalanced [forces] on it, from [ClothSolver.restForces], moving at [velocity]: three
     * numbers per vertex each.
     */
    public fun judge(forces: DoubleArray, velocity: DoubleArray): Rest {
        var worstForce = 0.0
        for ((level, patches) in levels.withIndex()) {
            val sums = DoubleArray(3 * counts[level])
            val areas = DoubleArray(counts[level])
            val masses = DoubleArray(counts[level])
            for (v in 0 until model.vertexCount) {
                if (model.pinned[v]) continue
                val p = patches[v]
                for (axis in 0 until 3) sums[3 * p + axis] += forces[3 * v + axis]
                areas[p] += area[v]
                masses[p] += model.mass[v]
            }
            for (p in 0 until counts[level]) {
                if (masses[p] == 0.0) continue
                val force = sqrt(sums[3 * p] * sums[3 * p] + sums[3 * p + 1] * sums[3 * p + 1] + sums[3 * p + 2] * sums[3 * p + 2])
                val allowed = masses[p] * gravity * visible / sqrt(areas[p])
                worstForce = maxOf(worstForce, force / allowed)
            }
        }
        var worstSpeed = 0.0
        for (v in 0 until model.vertexCount) {
            if (model.pinned[v]) continue
            val i = 3 * v
            worstSpeed =
                maxOf(worstSpeed, sqrt(velocity[i] * velocity[i] + velocity[i + 1] * velocity[i + 1] + velocity[i + 2] * velocity[i + 2]))
        }
        return Rest(worstForce, worstSpeed / speedAllowed)
    }
}
