package com.isycat.nedo.gpu

import com.isycat.nedo.sim.IntRows
import com.isycat.nedo.sim.OptimizerWeights

/**
 * The network as the NeDO reference's CUDA code works it: tools/cuda/src/fused.h, which follows `nedo/nn/fused.py`
 * kernel by kernel. Only the CUDA path can run it. Set against NeDO's own it shows what the rest of our CUDA path costs,
 * and set against ours it shows what WGSL's way of asking for matrix cores costs.
 */
internal object Fused : NetworkKind {
    override fun network(optimizer: GpuOptimizer, weights: OptimizerWeights, graph: IntRows): GpuNetwork =
        FusedNetwork(optimizer, FusedWeights(weights), FusedGraph(graph))
}

/** Whether [Fused] runs here: the CUDA path says so in its name. */
internal val Gpu.runsFused: Boolean get() = name.startsWith("CUDA")

/** The trained numbers in the order fused.h reads them, with what follows a normalisation multiplied in, as there. */
private class FusedWeights(private val trained: OptimizerWeights) {
    private val halves = ArrayList<Float>()
    private val floats = ArrayList<Float>()

    /** Where each tensor starts: weights in runs of eight, everything else in numbers. */
    val places = LinkedHashMap<String, Int>()

    init {
        require(trained.width == WIDTH && trained.depth == 1) { "fused.h is for networks of one block, $WIDTH wide" }
        val whole = listOf(0 until HALF, HALF until WIDTH)
        val first = Layer("input_encoder.0", Layers.FEATURES, WIDTH)
        tiles("ENCODER_FIRST") { for (outputs in whole) tile(first, outputs, 0 until EIGHT * 2) }
        square("ENCODER_SECOND", Layer("input_encoder.2", WIDTH, WIDTH), whole)
        square("PROJECTION", Layer("blocks.0.projection", WIDTH, WIDTH), whole)
        val widen = Layer("blocks.0.mlp.0", WIDTH, Layers.WIDER * WIDTH, "blocks.0.norm2")
        val narrow = Layer("blocks.0.mlp.2", Layers.WIDER * WIDTH, WIDTH)
        tiles("MIDDLE") {
            for (chunk in 0 until Layers.WIDER * WIDTH step HALF) {
                for (inputs in whole) tile(widen, chunk until chunk + HALF, inputs)
                for (outputs in whole) tile(narrow, outputs, chunk until chunk + HALF)
            }
        }
        square("HEAD_FIRST", Layer("direction_head.0", WIDTH, WIDTH, "output_norm"), whole)
        val last = Layer("direction_head.2", WIDTH, AXES)
        tiles("HEAD_SECOND") { for (inputs in whole) tile(last, 0 until EIGHT * 2, inputs) }
        numbers("NARROW_BIAS", narrow.bias(WIDTH))
        numbers("WIDEN_BIAS", widen.bias(Layers.WIDER * WIDTH))
        numbers("ENCODER_FIRST_BIAS", first.bias(WIDTH))
        numbers("ENCODER_SECOND_BIAS", Layer("input_encoder.2", WIDTH, WIDTH).bias(WIDTH))
        numbers("PROJECTION_BIAS", Layer("blocks.0.projection", WIDTH, WIDTH).bias(WIDTH))
        numbers("HEAD_FIRST_BIAS", Layer("direction_head.0", WIDTH, WIDTH, "output_norm").bias(WIDTH))
        numbers("HEAD_SECOND_BIAS", last.bias(EIGHT * 2))
        numbers("NORM_SCALE", trained.tensor("blocks.0.norm1.weight", WIDTH))
        numbers("NORM_SHIFT", trained.tensor("blocks.0.norm1.bias", WIDTH))
        val scale = Layer("scale_head.0", WIDTH, WIDTH, "output_norm")
        numbers("SCALE_FIRST", FloatArray(LANES * LANES) { scale.weight(it % LANES, it / LANES).toFloat() })
        numbers("SCALE_FIRST_BIAS", scale.bias(LANES))
        val axes = Layer("scale_head.2", WIDTH, AXES)
        numbers("SCALE_SECOND", FloatArray(4 * LANES) { axes.weight(it % 4, it / 4).toFloat() })
        numbers("SCALE_SECOND_BIAS", axes.bias(4))
    }

    val weights: IntArray = IntArray(halves.size / 2) { Layers.half(halves[2 * it]) or (Layers.half(halves[2 * it + 1]) shl 16) }
    val numbers: FloatArray = floats.toFloatArray()

    /** A layer from [inputs] to [outputs] numbers, that reads what comes out of the normalisation [after] where there is one. */
    private inner class Layer(private val name: String, private val inputs: Int, private val outputs: Int, after: String? = null) {
        private val rows = trained.tensor("$name.weight", inputs * outputs)
        private val scale = after?.let { trained.tensor("$it.weight", inputs) }
        private val shift = after?.let { trained.tensor("$it.bias", inputs) }

        fun weight(output: Int, input: Int): Double {
            if (output >= outputs || input >= inputs) return 0.0
            return rows[output * inputs + input].toDouble() * (scale?.get(input) ?: 1f)
        }

        fun bias(size: Int): FloatArray {
            val own = trained.tensor("$name.bias", outputs)
            return FloatArray(size) { output ->
                if (output >= outputs) return@FloatArray 0f
                val shifted = shift?.indices?.sumOf { rows[output * inputs + it].toDouble() * shift[it] } ?: 0.0
                (own[output] + shifted).toFloat()
            }
        }
    }

    private fun tiles(name: String, add: () -> Unit) {
        places[name] = halves.size / EIGHT
        add()
    }

    private fun tile(layer: Layer, outputs: IntRange, inputs: IntRange) {
        for (output in outputs) for (input in inputs) halves += layer.weight(output, input).toFloat()
    }

    private fun square(name: String, layer: Layer, whole: List<IntRange>) =
        tiles(name) { for (outputs in whole) for (inputs in whole) tile(layer, outputs, inputs) }

    private fun numbers(name: String, values: FloatArray) {
        places[name] = floats.size
        values.forEach { floats += it }
    }

    companion object {
        const val WIDTH = 96
        const val HALF = 64
        const val EIGHT = 8
        const val AXES = 3
        const val LANES = 128
    }
}

/** Who listens to whom, as the reference lays it out: every vertex's first neighbour, then every one's second, itself left out. */
private class FusedGraph(graph: IntRows) {
    val count = graph.start.size - 1

    /** Warps in a workgroup, and the vertices they work on. */
    val warps = if (count < LARGE) 2 else 4
    val block = 16 * warps
    val padded = groups(count, block) * block
    private val others = List(count) { v ->
        val heard = graph.items.slice(graph.start[v] until graph.start[v + 1])
        require(heard.count { it == v } == 1) { "vertex $v has to listen to itself once" }
        (heard - v).sorted()
    }
    val neighbours =
        IntArray(padded * maxOf(others.maxOf { it.size }, 1)) { others.getOrNull(it % padded)?.getOrNull(it / padded) ?: padded }
    val most = IntArray(padded / block) { b -> (b * block until minOf((b + 1) * block, count)).maxOf { others[it].size } }
    val inverseDegree = FloatArray(padded) { v -> others.getOrNull(v)?.let { 1f / (it.size + 1) } ?: 1f }

    private companion object {
        /** From this many vertices on the reference takes the larger workgroups. */
        const val LARGE = 12000
    }
}

private class FusedNetwork(private val optimizer: GpuOptimizer, private val weights: FusedWeights, private val graph: FusedGraph) :
    GpuNetwork {
    private val gpu = optimizer.make.gpu
    private val count = optimizer.count
    private val memory = ArrayList<GpuBuffer>()
    private val steps = ArrayList<Triple<GpuProgram, GpuBindings, Int>>()

    /** Vertices to a workgroup of the first program, and how many of those there are. */
    private val rows = generateSequence(LEAST_ROWS) { 2 * it }.first { it >= groups(count, MOST_PARTS) }
    private val parts = generateSequence(1) { 2 * it }.first { it >= groups(count, rows) }

    init {
        val padded = graph.padded.toLong()
        val raw = kept("free gradient", 12L * count)
        val stat = kept("gradient parts", 4L * (3 * parts + 4))
        val pool = kept("pool", 8L * FusedWeights.LANES)
        val states = kept("encoded states", 2L * FusedWeights.WIDTH * padded)
        val normal = kept("normalised states", 2L * FusedWeights.WIDTH * padded)
        val direction = kept("directions", 16 * padded)
        val tiles = filled("weight tiles", weights.weights)
        val numbers = kept("network numbers", 4L * weights.numbers.size).also { gpu.write(it, weights.numbers) }
        val inverse = kept("inverse degrees", 4 * padded).also { gpu.write(it, graph.inverseDegree) }
        with(optimizer) {
            step("fused_reduce", 4, groups(count, rows), gradient, pinnedBuffer, state, raw, stat, pool)
            step(
                "fused_encode", graph.warps, graph.most.size,
                raw, lastGradient, lastUpdate, pinnedBuffer, stat, tiles, numbers, states, normal, state,
            )
            step(
                "fused_update", graph.warps, graph.most.size,
                filled(
                    "neighbours",
                    graph.neighbours,
                ),
                filled("most neighbours", graph.most), inverse, states, normal, tiles, numbers, pool, direction,
            )
            step(
                "fused_finish", 4, groups(count, FINISHED_ROWS),
                pool, direction, stat, numbers, raw, control, state, update, lastUpdate, lastGradient,
            )
        }
    }

    private fun kept(label: String, bytes: Long) = gpu.buffer(label, bytes).also { memory += it }

    private fun filled(label: String, numbers: IntArray) = kept(label, 4L * numbers.size).also { gpu.write(it, numbers) }

    private fun step(entry: String, warps: Int, groups: Int, vararg buffers: GpuBuffer) {
        val defined = mapOf(
            "WARPS" to warps,
            "SLOTS" to buffers.size + 1,
            "ROWS" to rows,
            "PARTS" to parts,
            "PADDED" to graph.padded,
            "LOG_REACH" to SceneValue.LOG_REACH.ordinal,
            "MIN_LOG_SCALE" to "${GpuOptimizer.MIN_LOG_SCALE}f",
        ) + weights.places
        val code = defined.entries.joinToString("", MARK) { (name, value) -> "#define $name $value\n" }
        val program = gpu.program(entry, code, entry, List(buffers.size + 1) { Slot.WRITE })
        steps += Triple(program, gpu.bindings(program, listOf(optimizer.make.scene.buffer) + buffers), groups)
    }

    override fun propose(encoder: GpuEncoder) {
        for ((program, bindings, groups) in steps) encoder.run(program, bindings, groups)
    }

    override fun close() {
        steps.forEach { it.second.close() }
        memory.forEach { it.close() }
    }

    private companion object {
        /** What tells the library in tools/cuda that a program is one of fused.h's. */
        const val MARK = "// fused.h\n"
        const val LEAST_ROWS = 64
        const val MOST_PARTS = 256
        const val FINISHED_ROWS = 512
    }
}
