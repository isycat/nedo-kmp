package com.isycat.nedo.gpu

import com.isycat.nedo.sim.IntRows
import com.isycat.nedo.sim.OptimizerWeights

/**
 * The network where matrix cores hand one layer's results to the next in registers, as the NeDO reference's fused kernels
 * do, in one of the ways that [Gpu.multiplies] names. `Together` passes them through the memory a workgroup shares, which on an NVIDIA L4 made the largest program take
 * twice as long as NeDO's. Its two large programs are made ahead of time: see [Ahead] and src/commonMain/glsl.
 */
internal data class MatrixPrograms(val products: Products) : NetworkKind {
    override fun network(optimizer: GpuOptimizer, weights: OptimizerWeights, graph: IntRows): GpuNetwork {
        val (encode, update) = Ahead.entries.filter { it.products == products }
        return RegisterNetwork(optimizer, weights, graph, encode, update)
    }

    /** Whether [gpu] can work it, for a state [width] numbers wide. */
    fun fits(width: Int, gpu: Gpu): Boolean = products in gpu.multiplies && gpu.halves && width == WIDTH

    companion object {
        const val WIDTH = 96

        /** Bytes the invocations of a workgroup share: `held` in registers.glsl. */
        const val SHARED = 2048 * 16

        /** All of it that the library uses and [gpu] can do for a state [width] numbers wide, the one with the least work first. */
        fun all(width: Int, gpu: Gpu): List<MatrixPrograms> =
            (Products.entries - Products.NVIDIA).map(::MatrixPrograms).filter { it.fits(width, gpu) }
    }
}

private class RegisterNetwork(
    optimizer: GpuOptimizer,
    trained: OptimizerWeights,
    graph: IntRows,
    encode: Ahead,
    update: Ahead,
) : GpuNetwork {
    private val gpu = optimizer.make.gpu
    private val memory = ArrayList<GpuBuffer>()
    private val passes: List<Pass>

    init {
        check(SceneValue.CLOTH.ordinal == 0 && SceneValue.RUN.ordinal == RUN) {
            "registers.glsl has the scene's first numbers in another order"
        }
        val ready = RegisterWeights(trained)
        val count = optimizer.count
        val tiles = groups(count, TILE)
        val states = kept("states", 2L * tiles * TILE * MatrixPrograms.WIDTH * 2)
        val raw = kept("raw", 12L * count)
        val weights = filled("weights", ready.weights)
        val numbers = kept("network numbers", 4L * ready.numbers.size).also { gpu.write(it, ready.numbers) }
        val rows = filled("graph rows", graph.start.copyOf(count + 1))
        val items = filled("graph items", if (graph.items.isEmpty()) IntArray(1) else graph.items)
        val head = Layers.stateHead(trained)
        passes = with(optimizer) {
            listOf(
                describing(head),
                make.ahead(
                    encode, tiles, "rrrrrrrw",
                    gradient, lastGradient, lastUpdate, pinnedBuffer, state, weights, numbers, states,
                ),
                make.ahead(update, tiles, "rrrrrww", rows, items, states, weights, numbers, raw, state),
                finishing(head + ready.scaleHead, raw, numbers),
            )
        }
    }

    private fun kept(label: String, bytes: Long) = gpu.buffer(label, bytes).also { memory += it }

    private fun filled(label: String, numbers: IntArray) = kept(label, 4L * numbers.size).also { gpu.write(it, numbers) }

    override fun propose(encoder: GpuEncoder): Unit = passes.forEach { it.run(encoder) }

    override fun close(): Unit = memory.forEach { it.close() }

    private companion object {
        /** Vertices to a workgroup: `BLOCK` in registers.glsl. */
        const val TILE = 64

        /** Where registers.glsl has the scene's `run`. */
        const val RUN = 6
    }
}

/**
 * The trained numbers in the order in which encode.comp and update.comp take them, whose constants say where each tensor
 * starts. A layer's weights are rows of an output's each. Those of a layer that reads a normalised state have the scale
 * that follows the normalisation multiplied in, and its bias the shift.
 */
private class RegisterWeights(private val trained: OptimizerWeights) {
    private val large = ArrayList<Float>()
    private val small = ArrayList<Float>()

    /** Where finish_proposal.wgsl finds the scale head in [numbers]. */
    val scaleHead: String

    init {
        require(trained.width == WIDTH && trained.depth == 1) { "these programs are for networks of one block, $WIDTH wide" }
        val all = 0 until WIDTH
        val trainedLayers = TrainedLayers(trained)
        val first = trainedLayers.encoderFirst
        val second = trainedLayers.encoderSecond
        val projection = trainedLayers.projection
        val widen = trainedLayers.widen
        val narrow = trainedLayers.narrow
        val headFirst = trainedLayers.headFirst
        val headSecond = trainedLayers.headSecond
        first.rows(all, 0 until SIDE)
        second.rows(all, all)
        projection.rows(all, all)
        for (part in 0 until WIDE step PART) {
            widen.rows(part until part + PART, all)
            narrow.rows(all, part until part + PART)
        }
        headFirst.rows(all, all)
        headSecond.rows(0 until SIDE, all)
        first.bias()
        second.bias()
        projection.bias()
        widen.bias()
        narrow.bias()
        headFirst.bias()
        headSecond.bias(SIDE)
        norm("output_norm")
        small.add(Layers.largestState(trained))
        scaleHead = listOf("SCALE0" to "scale_head.0", "SCALE2" to "scale_head.2").joinToString("") { (name, layer) ->
            val outputs = if (name == "SCALE0") WIDTH else AXES
            val weight = small.size
            small.addAll(trained.tensor("$layer.weight", WIDTH * outputs).asList())
            val bias = small.size
            small.addAll(trained.tensor("$layer.bias", outputs).asList())
            "const ${name}_WEIGHT: u32 = ${weight}u;\nconst ${name}_BIAS: u32 = ${bias}u;\n"
        }
    }

    /** Two 16-bit floats to a whole number. */
    val weights: IntArray = IntArray(large.size / 2) { Layers.half(large[2 * it]) or (Layers.half(large[2 * it + 1]) shl 16) }
    val numbers: FloatArray = small.toFloatArray()

    private fun norm(name: String) {
        small.addAll(trained.tensor("$name.weight", WIDTH).asList())
        small.addAll(trained.tensor("$name.bias", WIDTH).asList())
    }

    /** Keeps some of the weights. Rows and columns that are not there are zeros. */
    private fun TrainedLayer.rows(some: IntRange, of: IntRange) {
        for (output in some) {
            for (input in of) large.add(if (output < outputs && input < inputs) weights[output * inputs + input] else 0f)
        }
    }

    /**
     * Keeps the biases, with room for [size]. The weights are kept as 16-bit floats. What a layer reads is much the same for
     * every vertex, so what the rounding does to its sums is too, and would push all of the cloth one way. The bias takes that
     * out again.
     */
    private fun TrainedLayer.bias(size: Int = outputs) {
        for (output in 0 until size) small.add(if (output < outputs) (biases[output] + lost(output)).toFloat() else 0f)
    }

    /** What rounding its weights usually takes from an output. */
    private fun TrainedLayer.lost(output: Int): Double = (0 until inputs).sumOf {
        val weight = weights[output * inputs + it]
        (weight.toDouble() - Layers.whole(Layers.half(weight))) * usual[it]
    }

    private companion object {
        const val WIDTH = MatrixPrograms.WIDTH
        const val WIDE = Layers.WIDER * WIDTH
        const val SIDE = MatrixCores.SIDE

        /** The numbers of the wide middle that are worked at a time. */
        const val PART = 64
        const val AXES = TrainedLayers.AXES
    }
}
