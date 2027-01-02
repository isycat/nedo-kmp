package com.isycat.nedo.gpu

import com.isycat.nedo.sim.CoarseLevel
import com.isycat.nedo.sim.IntRows
import com.isycat.nedo.sim.OptimizerWeights
import kotlin.math.ln

/**
 * Makes proposals for the cloth of [full] on a coarser one, which the network reaches further in and which costs it a quarter: see [CoarseLevel]. It is told the
 * forces on the full cloth and the move that was last made there, whoever proposed it, and the move it asks for is cut short by the full cloth's contacts like
 * any other.
 *
 * @param reach what the network takes for the length that steps are measured in: the same on both.
 */
internal class GpuCoarse(
    make: Passes,
    private val full: GpuOptimizer,
    weights: OptimizerWeights,
    graph: IntRows,
    network: NetworkKind,
    reach: Double,
) : AutoCloseable {
    private val gpu = make.gpu
    private val level = CoarseLevel(graph)
    private val scene = Scene(gpu).also {
        it[SceneValue.CLOTH] = level.count
        it[SceneValue.POINTS] = level.count
        it[SceneValue.RUN] = GpuOptimizer.run(level.count)
        it[SceneValue.REACH] = reach
        it[SceneValue.LOG_REACH] = ln(reach)
        it.write()
    }
    private val own = Passes(gpu, scene, make.exact)
    private val coarse = GpuOptimizer(own, weights, BooleanArray(level.count), level.neighbours, full.control, network)

    private val parts = List(level.count) { ArrayList<Int>() }.also { all ->
        for (i in level.from.indices) if (level.weights[i] > 0) all[level.from[i]] += i
    }
    private val starts = gpu.buffer("coarse starts", Int.SIZE_BYTES * (level.count + 1L)).also {
        gpu.write(it, parts.runningFold(0) { sum, of -> sum + of.size }.toIntArray())
    }
    private val shares = gpu.buffer("coarse parts", PAIR * parts.sumOf { it.size }).also {
        gpu.write(it, parts.flatten().flatMap { i -> listOf(i / MOST, level.weights[i].toFloat().toRawBits()) }.toIntArray())
    }
    private val middles = gpu.buffer("middles", PAIR * level.from.size).also {
        gpu.write(
            it,
            IntArray(2 * level.from.size) { i ->
                if (i % 2 == 0) {
                    level.from[i / 2]
                } else {
                    level.weights[i / 2].toFloat().toRawBits()
                }
            },
        )
    }

    /** The step scale after the last whole step. The rest that an optimizer remembers it is told anew for every proposal. */
    private val kept = gpu.buffer("coarse step scale", GpuOptimizer.SCALE).also {
        gpu.write(it, FloatArray(3) { ln(weights.initialScale).toFloat() })
    }

    private val told = listOf(
        down(mean = false, full.gradient, coarse.gradient),
        down(mean = false, full.lastGradient, coarse.lastGradient),
        down(mean = true, full.lastUpdate, coarse.lastUpdate),
    )
    private val up = make.pass(
        "const MOST: u32 = ${MOST}u;\n" + Shaders.COARSE_UP, "coarse_up", full.count, "rrrww",
        middles, coarse.update, full.gradient, full.update, full.lastGradient,
    )
    private val keeping = make.pass(Shaders.COARSE_KEEP, "coarse_keep", 1, "rrw", coarse.state, full.control, kept)

    private fun down(mean: Boolean, from: GpuBuffer, to: GpuBuffer) =
        own.pass("const MEAN: bool = $mean;\n" + Shaders.COARSE_DOWN, "coarse_down", level.count, "rrrw", starts, shares, from, to)

    /** Records one proposal: it reads and writes what [GpuOptimizer.propose] of the full cloth would, except for its step scale. */
    fun propose(encoder: GpuEncoder) {
        told.forEach { it.run(encoder) }
        coarse.propose(encoder)
        up.run(encoder)
    }

    /** Records the end of a step. */
    fun keep(encoder: GpuEncoder): Unit = keeping.run(encoder)

    /** Goes back to the end of the last whole step. */
    fun recall() {
        val encoder = gpu.encoder()
        encoder.copy(kept, coarse.state, GpuOptimizer.SCALE)
        encoder.submit()
    }

    override fun close() {
        coarse.close()
        own.close()
        listOf(starts, shares, middles, kept).forEach { it.close() }
    }

    private companion object {
        const val MOST = CoarseLevel.MOST
        const val PAIR = 8L
    }
}
