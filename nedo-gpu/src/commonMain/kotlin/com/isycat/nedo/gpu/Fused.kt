package com.isycat.nedo.gpu

import com.isycat.nedo.sim.IntRows
import com.isycat.nedo.sim.OptimizerWeights

/**
 * The network as the NeDO reference's CUDA code works it: tools/cuda/src/fused.h, which follows `nedo/nn/fused.py`
 * kernel by kernel. Only [Gpu.runsFused] can run it.
 */
internal object Fused : NetworkKind {
    /** Whether [gpu] can work it, for a state [width] numbers wide. */
    fun fits(width: Int, gpu: Gpu): Boolean = gpu.runsFused && gpu.halves && width == FusedWeights.WIDTH

    override fun network(optimizer: GpuOptimizer, weights: OptimizerWeights, graph: IntRows): GpuNetwork =
        FusedNetwork(optimizer, FusedWeights(weights), graph, null)
}

/** As [Fused], with [warps] teams of 16 vertices to a workgroup whatever the cloth, for timings. There are programs for 2 and 4. */
internal data class FusedBy(val warps: Int) : NetworkKind {
    override fun network(optimizer: GpuOptimizer, weights: OptimizerWeights, graph: IntRows): GpuNetwork =
        FusedNetwork(optimizer, FusedWeights(weights), graph, warps)
}

/**
 * The programs of fused.h for a network whose weights lie at [places]. The two large ones come for workgroups of two sizes, and
 * a core has room for more vertices in large ones, where one set of weights serves more of them.
 */
private class FusedPrograms(private val gpu: Gpu, private val places: Map<String, Int>) {
    fun program(entry: String, warps: Int): GpuProgram {
        val slots = SLOTS.getValue(entry)
        val defined = mapOf(
            "WARPS" to warps,
            "SLOTS" to slots,
            "LOG_REACH" to SceneValue.LOG_REACH.ordinal,
            "MIN_LOG_SCALE" to "${GpuOptimizer.MIN_LOG_SCALE}f",
        ) + places
        val code = defined.entries.joinToString("", MARK) { (name, value) -> "#define $name $value\n" }
        return gpu.program(entry, code, entry, List(slots) { Slot.WRITE })
    }

    /** That of the large program for which the fewest rows fit. The small ones end long before a limit of theirs would matter. */
    fun saturation(warps: Int): Saturation? = (gpu as? KnownCores)?.let { known ->
        val large = listOf("fused_encode", "fused_update").map { known.footprint(program(it, warps)) }
        large.map { Saturation(known.cores, it, ROWS * warps) }.minBy { it.full }
    }

    /**
     * Warps to a workgroup for cloth of [count] vertices: as many as need the fewest loads of the cores, which follows from the GPU
     * and the programs alone. The reference changes over at 12,000 vertices on every card.
     *
     * Where both sizes need as many loads, large workgroups are the faster: on an RTX 4080 a proposal for 5,776 vertices took
     * .044 ms in them and .056 in small ones, for 9,604 .046 and .061, each of them one load. Smaller cloth is still to be timed.
     *
     * A card of a family that was never timed is calculated alike: its driver tells the same numbers, and a wrong choice costs time
     * but changes no result. Where nothing is known of the cores, which no driver for CUDA leaves out, all cloth gets large ones.
     */
    fun warps(count: Int): Int {
        val loads = saturation(MANY)?.loads(count) ?: 1
        return if (loads > 1 && checkNotNull(saturation(FEW)).loads(count) < loads) FEW else MANY
    }

    companion object {
        /** Vertices that a warp works on. */
        const val ROWS = 16
        private const val FEW = 2
        private const val MANY = 4

        /** What tells the library in tools/cuda that a program is one of fused.h's. */
        private const val MARK = "// fused.h\n"

        /** How many buffers each program uses, with the scene. */
        private val SLOTS = mapOf("fused_reduce" to 7, "fused_encode" to 11, "fused_update" to 10, "fused_finish" to 11)
    }
}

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
private class FusedGraph(graph: IntRows, warps: Int) {
    val count = graph.start.size - 1

    /** The vertices that a workgroup of [warps] works on. */
    val block = FusedPrograms.ROWS * warps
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
}

private class FusedNetwork(private val optimizer: GpuOptimizer, private val weights: FusedWeights, listening: IntRows, asked: Int?) :
    GpuNetwork {
    private val gpu = optimizer.make.gpu
    private val count = optimizer.count
    private val programs = FusedPrograms(gpu, weights.places)
    private val warps = asked ?: programs.warps(count)
    private val graph = FusedGraph(listening, warps)
    private val memory = ArrayList<GpuBuffer>()
    private val steps = ArrayList<Triple<GpuProgram, GpuBindings, Int>>()

    override val saturation: Saturation? = programs.saturation(warps)

    /** Vertices to a workgroup of the first program, as fused.h has it too, and how many of those there are. */
    private val rows = generateSequence(LEAST_ROWS) { 2 * it }.first { it >= groups(count, MOST_PARTS) }
    private val parts = groups(count, rows)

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
                "fused_encode", warps, graph.most.size,
                raw, lastGradient, lastUpdate, pinnedBuffer, stat, tiles, numbers, states, normal, state,
            )
            step(
                "fused_update", warps, graph.most.size,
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
        val program = programs.program(entry, warps)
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
        const val LEAST_ROWS = 64
        const val MOST_PARTS = 256
        const val FINISHED_ROWS = 512
    }
}
