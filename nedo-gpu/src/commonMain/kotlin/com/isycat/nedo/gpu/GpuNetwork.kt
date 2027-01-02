package com.isycat.nedo.gpu

import com.isycat.nedo.sim.IntRows
import com.isycat.nedo.sim.OptimizerWeights

/** What turns an optimizer's gradient into its proposed step. */
internal interface GpuNetwork : AutoCloseable {
    /** Records one proposal of the [GpuOptimizer] it was made for. */
    fun propose(encoder: GpuEncoder)

    /** How much of the GPU its largest program fills, or null where that can't be calculated: then only one network is worked at a time. */
    val saturation: Saturation? get() = null
}

/** A way to work the network. */
internal interface NetworkKind {
    /** The network with [weights] for [optimizer], whose vertices listen to each other as [graph] says. */
    fun network(optimizer: GpuOptimizer, weights: OptimizerWeights, graph: IntRows): GpuNetwork

    companion object {
        /** What suits [gpu] and a state [width] numbers wide. */
        fun of(width: Int, gpu: Gpu): NetworkKind = Fused.takeIf { it.fits(width, gpu) }
            ?: MatrixPrograms.all(width, gpu).firstOrNull() ?: Tiling.of(width, gpu)
    }
}

/**
 * The network as WGSL programs, in four passes as the NeDO reference has it: the size of the gradient, the network in two that
 * take a tile of vertices to a workgroup (network.wgsl), then the step scale with the proposal itself. With matrix cores
 * the step scale is a pass of its own. Where
 * the GPU has 16-bit floats the network is worked in them, as the reference works it: proposals then differ from those
 * worked in 32 bits by a hundredth of the step scale at most.
 */
internal class TiledNetwork(private val optimizer: GpuOptimizer, weights: OptimizerWeights, graph: IntRows, tiling: Tiling) : GpuNetwork {
    private val make = optimizer.make
    private val gpu = make.gpu
    private val count = optimizer.count
    private val width = weights.width
    private val halves = gpu.halves
    private val tile = tiling.tile
    private val tiles = groups(count, tile)
    private val layers = Layers(weights, gpu, tiling)
    private val memory = ArrayList<GpuBuffer>()
    private val graphStart = kept("graph rows", 4L * (count + 1))
    private val graphItems = kept("graph items", 4L * maxOf(graph.items.size, 1))
    private val weightBuffer = kept("weights", 4L * layers.weights.size)
    private val numbers = kept("network numbers", 4L * layers.numbers.size)
    private val raw = kept("raw", 12L * count)
    private val bytes = layers.bytes?.let { all -> kept("weights in bytes", 4L * all.size).also { gpu.write(it, all) } }

    /** The sum of each tile's states, where they are not added up in the optimizer's state at once. */
    private val pooled = if (layers.poolsAtOnce) optimizer.state else kept("pooled states", 4L * width * tiles)
    private val passes = ArrayList<Pass>()

    init {
        gpu.write(weightBuffer, layers.weights)
        gpu.write(numbers, layers.numbers)
        gpu.write(graphStart, graph.start)
        gpu.write(graphItems, graph.items)
        with(optimizer) {
            passes += describing(layers.stateHead)
            fused()
            passes += if (layers.poolsAtOnce) listOf(finishing(layers.stateHead + layers.scaleHead(), raw, numbers)) else scaling()
        }
    }

    /** What ends a proposal elsewhere: the step scale, and the proposal itself. */
    private fun scaling(): List<Pass> = with(optimizer) {
        val code = layers.stateHead + "const TILE: u32 = ${tile}u;\n" + layers.scaleHead() + Shaders.POOL_SHARES + Shaders.POOL_TOTAL
        listOf(
            make.shared(code, "pool_total", 1, "wrwr", pooled, numbers, state, control),
            make.pass(
                Shaders.APPLY, "apply", count, "rrrrwwwr",
                raw, gradient, pinnedBuffer, state, update, lastGradient, lastUpdate, control,
            ),
        )
    }

    private fun kept(label: String, bytes: Long) = gpu.buffer(label, bytes).also { memory += it }

    /** The network in two programs. */
    private fun fused() {
        // Two states of every vertex, for whole tiles of them.
        val oneState = tiles * tile * width / 4
        val states = kept("states", 2L * oneState * if (halves) 8 else 16)
        with(optimizer) {
            passes += make.shared(
                layers.encode(oneState), "encode", tiles, "rrrrrrrw",
                gradient, lastGradient, lastUpdate, pinnedBuffer, state, weightBuffer, numbers, states,
            )
        }
        val code = layers.update(oneState)
        passes += if (bytes == null) {
            make.shared(code, "update", tiles, "rrrrrww", graphStart, graphItems, states, weightBuffer, numbers, raw, pooled)
        } else {
            make.shared(code, "update", tiles, "rrrrrwwr", graphStart, graphItems, states, weightBuffer, numbers, raw, pooled, bytes)
        }
    }

    override fun propose(encoder: GpuEncoder) {
        for (pass in passes) pass.run(encoder)
    }

    override fun close(): Unit = memory.forEach { it.close() }
}

/** The vertices a workgroup of finish_proposal.wgsl ends the proposal for. */
private const val FINISHED = 256

/** What begins a proposal, with [head] as `Layers.stateHead` has it. */
internal fun GpuOptimizer.describing(head: String): Pass =
    make.pass(head + Shaders.DESCRIBE, "describe", groups(count, GpuOptimizer.run(count)), "rrw", gradient, pinnedBuffer, state)

/** What ends a proposal where all tiles have added their states up in one place: [head] says where the scale head is in [numbers]. */
internal fun GpuOptimizer.finishing(head: String, raw: GpuBuffer, numbers: GpuBuffer): Pass {
    val into = aim?.takeIf { make.gpu.buffersAtOnce >= TO_AIM }
    val items = WORKGROUP * groups(count, FINISHED)
    val code = head + Shaders.FINISH_PROPOSAL
    aims = into != null
    return if (into == null) {
        make.pass(
            code + Shaders.STRIDE_OUT, "finish_proposal", items, "rrrwwrww",
            raw, gradient, numbers, state, lastGradient, control, update, lastUpdate,
        )
    } else {
        make.pass(
            code + Shaders.AIM_NOW, "finish_proposal", items, "rrrwwrrrrw",
            raw, gradient, numbers, state, lastGradient, control, into.candidate, into.inertial, pinnedBuffer, into.wanted,
        )
    }
}

/** The buffers that finish_proposal.wgsl uses with aim_now.wgsl. */
private const val TO_AIM = 10
