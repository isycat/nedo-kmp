package com.isycat.nedo.gpu

import com.isycat.nedo.sim.IntRows
import com.isycat.nedo.sim.OptimizerWeights
import kotlin.math.ln

/**
 * The learned optimizer on the GPU: the network of [com.isycat.nedo.sim.LearnedOptimizer] as compute programs,
 * with the memory it carries from one proposal to the next kept on the GPU too.
 *
 * One proposal costs O(V * width²) for V vertices. [GpuNetwork] is what makes it.
 *
 * The step scale is held to the scene's reach, the furthest a vertex may move at once, as the solver holds it after
 * every move, or the two would feed each other without bound.
 *
 * @param pinned vertices that never move.
 * @param graph for each vertex, the vertices it listens to, itself included.
 * @param control numbers the GPU keeps to decide what to do next. While the second is not zero nothing moves, and
 * proposals leave the optimizer's memory as it is. See cells.wgsl.
 * @param kind how the network is worked.
 * @param aim where a solver keeps what turns a proposal into where every vertex is wanted. See [aims].
 */
internal class GpuOptimizer(
    val make: Passes,
    weights: OptimizerWeights,
    pinned: BooleanArray,
    graph: IntRows,
    val control: GpuBuffer,
    kind: NetworkKind = NetworkKind.of(weights.width, make.gpu),
    val aim: Aim? = null,
) : AutoCloseable {
    private val gpu = make.gpu
    val count: Int = pinned.size
    private val initialLogScale = ln(weights.initialScale).toFloat()

    /** The energy's gradient at every vertex, three numbers each: what a proposal reads. */
    val gradient: GpuBuffer = gpu.buffer("gradient", 12L * count)

    /** The proposed step of every vertex, three numbers each: what a proposal writes. */
    val update: GpuBuffer = gpu.buffer("update", 12L * count)

    /**
     * The step that was last taken, three numbers per vertex. A proposal leaves its own step here; the solver
     * replaces it with what truncation let through.
     */
    val lastUpdate: GpuBuffer = gpu.buffer("last update", 12L * count)

    /** The logarithm of the step scale along x, y and z, then what a proposal hands from program to program. See state.wgsl. */
    val state: GpuBuffer = gpu.buffer("optimizer state", 4L * (STATE + weights.width + PART * PARTS))

    /** Which vertices are pinned: one whole number each, not zero for a pinned one. */
    val pinnedBuffer: GpuBuffer = gpu.buffer("pinned", 4L * count)

    /** The gradient of the last proposal, three numbers each, zero for a pinned vertex. */
    val lastGradient: GpuBuffer = gpu.buffer("last gradient", 12L * count)
    private val network: GpuNetwork

    /** See [GpuNetwork.saturation]. */
    val saturation: Saturation? get() = network.saturation

    /** Whether a proposal also says where every vertex is wanted, which it does for a solver where the network ends in a pass that can. */
    var aims: Boolean = false
        internal set

    init {
        gpu.write(pinnedBuffer, IntArray(count) { if (pinned[it]) 1 else 0 })
        reset()
        network = kind.network(this, weights, graph)
    }

    /** Records one proposal: it reads [gradient] and writes [update], and moves the optimizer's memory on. */
    fun propose(encoder: GpuEncoder): Unit = network.propose(encoder)

    /** Forgets what earlier proposals did, as before the first step. */
    fun reset() {
        gpu.write(lastGradient, FloatArray(3 * count))
        gpu.write(lastUpdate, FloatArray(3 * count))
        gpu.write(state, FloatArray(STATE) { if (it < 3) initialLogScale else 0f })
    }

    /** Bytes of what the optimizer remembers from one time step to the next: [lastGradient], [lastUpdate] and the step scale. */
    val remembered: Long get() = lastGradient.bytes + lastUpdate.bytes + SCALE

    /** What it remembers before the first step, as [recall] takes it. */
    fun nothing(): FloatArray = FloatArray(6 * count + 3) { if (it < 6 * count) 0f else initialLogScale }

    /** Has the optimizer remember what lies [offset] bytes into [kept], where finish.wgsl put it after a time step. */
    fun recall(kept: GpuBuffer, offset: Long) {
        val encoder = gpu.encoder()
        encoder.copy(kept, lastGradient, lastGradient.bytes, fromOffset = offset)
        encoder.copy(kept, lastUpdate, lastUpdate.bytes, fromOffset = offset + lastGradient.bytes)
        encoder.copy(kept, state, SCALE, fromOffset = offset + lastGradient.bytes + lastUpdate.bytes)
        encoder.submit()
    }

    override fun close() {
        network.close()
        listOf(gradient, update, lastUpdate, state, lastGradient, pinnedBuffer).forEach { it.close() }
    }

    /**
     * @property candidate where every vertex is.
     * @property inertial where it would go by its velocity alone, or is held if it is pinned.
     * @property wanted where it is wanted: what a proposal writes, for the cloth's vertices.
     */
    class Aim(val candidate: GpuBuffer, val inertial: GpuBuffer, val wanted: GpuBuffer)

    companion object {
        /** The fewest vertices each invocation of describe.wgsl looks at. */
        private const val LEAST_RUN = 16

        /** The most workgroups it runs in, and the numbers each leaves: every one is read again for every tile of vertices. */
        private const val PARTS = 64
        private const val PART = 4

        /** How many vertices each of its invocations looks at, of [count] in all: the scene's RUN. */
        fun run(count: Int): Int = maxOf(LEAST_RUN, groups(count, PARTS * WORKGROUP))

        /** Numbers in the optimizer's state in front of the sum of the network's states. */
        const val STATE = 8

        /** Bytes of the step scale. */
        private const val SCALE = 12L

        /** The least the logarithm of the step scale can be. */
        const val MIN_LOG_SCALE = -20.0
    }
}
