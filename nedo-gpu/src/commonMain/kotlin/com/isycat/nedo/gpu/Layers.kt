package com.isycat.nedo.gpu

import com.isycat.nedo.sim.OptimizerWeights
import kotlin.math.abs
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * The learned optimizer's trained numbers as its programs read them, and its layers written out as WGSL.
 *
 * The large layers' weights are in [weights], as 16-bit floats where [halves] and as 32-bit floats elsewhere, in
 * blocks of four outputs by four inputs, or of sixteen by sixteen where a GPU's [MatrixCores] multiply: in each block
 * an input's weights for all its outputs lie side by side. Where a workgroup fetches them once for all ([Staging]), they
 * lie in the order in which the programs go through them. Everything else is in [numbers], as 32-bit floats. Every tensor
 * starts at a multiple of four numbers.
 */
internal class Layers(private val trained: OptimizerWeights, private val gpu: Gpu, private val tiling: Tiling) {
    private val halves = gpu.halves
    private val width = trained.width
    private val quarter = width / BLOCK
    private val side = if (tiling is Together) MatrixCores.SIDE else BLOCK
    private val large = Store()
    private val small = Store()

    /** The weights of the block's wide middle, four to a number, where the tiling works it in [bytes][Tiling.bytes]. */
    val bytes: IntArray? = if (tiling.bytes) inBytes() else null

    init {
        require(trained.depth == 1 && width % WIDTHS == 0) {
            "the GPU runs networks of one block whose width is a multiple of $WIDTHS, not ${trained.depth} of $width"
        }
        if (tiling.staged) {
            large.add(ENCODING, steps("input_encoder.0", FEATURES, width) + steps("input_encoder.2", width, width))
            large.add(UPDATING, updating())
            for ((name, outputs) in STAGED) {
                if (!small.has("$name.bias")) small.add("$name.bias", trained.tensor("$name.bias", outputs * width))
            }
        } else {
            blocked("input_encoder.0", FEATURES, width)
            blocked("input_encoder.2", width, width)
            blocked("blocks.0.projection", width, width)
            if (!tiling.bytes) {
                blocked("blocks.0.mlp.0", width, WIDER * width)
                blocked("blocks.0.mlp.2", WIDER * width, width)
            }
            blocked("direction_head.0", width, width)
        }
        blocked("direction_head.2", width, AXES, BLOCK)
        for (norm in listOf("blocks.0.norm1", "blocks.0.norm2", "output_norm")) {
            small.add("$norm.weight", trained.tensor("$norm.weight", width))
            small.add("$norm.bias", trained.tensor("$norm.bias", width))
        }
        small.add("scale_head.0.weight", trained.tensor("scale_head.0.weight", width * width))
        small.add("scale_head.0.bias", trained.tensor("scale_head.0.bias", width))
        small.add("scale_head.2.weight", trained.tensor("scale_head.2.weight", width * AXES))
        small.add("scale_head.2.bias", trained.tensor("scale_head.2.bias", AXES))
    }

    /** The large layers' weights, two to a whole number as 16-bit floats, or the bits of one 32-bit float in each. */
    val weights: IntArray = large.numbers().let { all ->
        if (halves) {
            IntArray((all.size + 1) / 2) { half(all[2 * it]) or (half(if (2 * it + 1 < all.size) all[2 * it + 1] else 0f) shl HALF_BITS) }
        } else {
            IntArray(all.size) { all[it].toRawBits() }
        }
    }

    /** The biases, the normalisations' scales and shifts, and the scale head. */
    val numbers: FloatArray = small.numbers()

    /**
     * Whether the tiles add their states up in one place, atomically. Not where matrix cores work: a program for them follows
     * Vulkan's own memory model, in which naga writes atomics on buffers that need more than it asks the GPU for.
     */
    val poolsAtOnce: Boolean = tiling is Shares

    /** See [stateHead]. */
    val stateHead: String = stateHead(trained)

    /** What both of the network's programs start with. */
    private val head = "alias real = ${if (halves) "f16" else "f32"};\nconst TILE: u32 = ${tiling.tile}u;\n" +
        "const LANES: u32 = ${tiling.lanes(width)}u;\n" +
        "const BLOCKS: u32 = ${tiling.blocks(width)}u;\nconst VERTICES: u32 = ${tiling.vertices}u;\n" +
        "const QUARTER: u32 = ${quarter}u;\n" + stateHead +
        listOf("NORM1" to "blocks.0.norm1", "NORM2" to "blocks.0.norm2", "NORM3" to "output_norm").joinToString("") { (name, norm) ->
            vector("${name}_SCALE", small, "$norm.weight") + vector("${name}_SHIFT", small, "$norm.bias")
        } + bytesHead() + vector("NARROW_BIAS", small, "blocks.0.mlp.2.bias") + vector("HEAD2_BIAS", small, "direction_head.2.bias") +
        vector("HEAD2_WEIGHT", large, "direction_head.2.weight") + tiling.memory()

    private val code = when (tiling) {
        is Shares -> SharedLayers(width, tiling, ::weightsOf, ::biasOf)
        is Together -> MatrixLayers(width, tiling, ::weightsOf, ::biasOf)
    }

    /** The vector a layer's weights start at, unless they are staged: then only the order in which they come counts. */
    private fun weightsOf(tensor: String) = if (tiling.staged) 0 else large.at("$tensor.weight") / BLOCK

    private fun biasOf(tensor: String) = small.at("$tensor.bias") / BLOCK

    /** Where a tile's states lie in the memory a workgroup shares: see [Tiling]. */
    private fun Tiling.memory() = "const STAGE_GAP: u32 = ${stageGap}u;\n" + when (this) {
        is Shares ->
            "const PLACES: u32 = TILE * QUARTER + TILE / VERTICES * ${Shares.GAP}u;\n" +
                "fn place(v: u32, i: u32) -> u32 {\n    return v * QUARTER + v / VERTICES * ${Shares.GAP}u + i;\n}\n"
        is Together ->
            "const SPAN: u32 = QUARTER + ${Together.GAP}u;\nconst PLACES: u32 = TILE * SPAN;\n" +
                "fn place(v: u32, i: u32) -> u32 {\n    return v * SPAN + i;\n}\n" +
                "const MADE_SPAN: u32 = QUARTER + ${madeGap}u;\nvar<workgroup> products: array<vec4<${cores.sums}>, TILE * MADE_SPAN>;\n" +
                "fn made(v: u32, i: u32) -> u32 {\n    return v * MADE_SPAN + i;\n}\n"
    }

    /** The program that encodes every vertex, of a cloth whose states take [states] vectors. */
    fun encode(states: Int): String = fused(states, ENCODING) + Shaders.FEATURES + Shaders.ENCODE +
        code.layer("encoder_first", "input_encoder.0", Source("normed"), "${tiling.inner}[at] = $ACTIVE;", inputs = FEATURES) +
        code.layer("encoder_second", "input_encoder.2", Source(tiling.inner), "kept[k] = sum;")

    /** The program that does the rest. */
    fun update(states: Int): String = fused(states, UPDATING) + (if (poolsAtOnce) Shaders.POOL_NOW else Shaders.POOL_LATER) +
        Shaders.UPDATE + code.hear("states[STATES") +
        code.layer("projection", "blocks.0.projection", Source("normed"), "kept[k] += sum;") +
        code.middle("blocks.0.mlp.0", "blocks.0.mlp.2", BENT) +
        code.layer("head_first", "direction_head.0", Source("normed"), "${tiling.inner}[at] = $ACTIVE;")

    /**
     * What a workgroup's layers read: states after normalisation, and the inside of a layer pair. A step of staged weights
     * ends when all invocations have read what they need of it, so that matrix cores, which keep what goes into the middle
     * in registers, can have the inside of a layer pair written over what went into it: that leaves room for more vertices.
     */
    private fun fused(states: Int, weights: String): String {
        val steps = if (tiling.staged) {
            "const FIRST_WEIGHT: u32 = ${large.at(
                weights,
            ) / BLOCK}u;\nconst STEPS: u32 = ${large.size(weights) / (Staging.INPUTS * width)}u;\n" +
                Shaders.STAGED
        } else {
            Shaders.NOT_STAGED
        }
        return head + "const STATES: u32 = ${states}u;\n" +
            setOf("normed", tiling.inner).joinToString("") { "var<workgroup> $it: array<vec4<real>, PLACES>;\n" } +
            gpu.lane() + steps + Shaders.NETWORK +
            "fn inner_at(v: u32, i: u32) -> vec4<f32> {\n    return vec4<f32>(${tiling.inner}[place(v, i)]);\n}\n\n" +
            "var<private> team: u32;\n\n" +
            "fn begin(me: Lane) {\n    stage_first(me.index);\n${if (tiling is Together && tiling.staged) "    team = me.team;\n" else ""}}\n"
    }

    /** Where the scale head's numbers start, for the program that moves the step scale. */
    fun scaleHead(): String = listOf("SCALE0" to "scale_head.0", "SCALE2" to "scale_head.2").joinToString("") { (name, tensor) ->
        "const ${name}_WEIGHT: u32 = ${small.at("$tensor.weight")}u;\nconst ${name}_BIAS: u32 = ${small.at("$tensor.bias")}u;\n"
    }

    /** Keeps the block's wide middle in whole numbers: first all of the layer that widens, then the one back. */
    private fun inBytes(): IntArray {
        val layers = TrainedLayers(trained)
        val widen = ByteLayer(layers.widen, fine = false)
        val narrow = ByteLayer(layers.narrow, fine = true)
        for ((name, layer) in listOf("blocks.0.mlp.0" to widen, "blocks.0.mlp.2" to narrow)) {
            small.add("$name.bias", layer.biases)
            small.add("$name.scale", layer.scale)
            small.add("$name.shift", layer.shift)
            small.add("$name.units", layer.units)
        }
        return ((0 until WIDER).map { widen.packed(it * width, 0) } + (0 until WIDER).map { narrow.packed(0, it) })
            .reduce { all, part -> all + part }
    }

    private fun bytesHead(): String = if (!tiling.bytes) {
        ""
    } else {
        "const WIDER: u32 = ${WIDER}u;\nconst MEAN_SPAN: u32 = QUARTER + ${Shares.GAP}u;\n" +
            "const BYTES: u32 = ${checkNotNull(
                bytes,
            ).size / BLOCK}u;\nconst WIDEN: u32 = 0u;\nconst NARROW: u32 = ${WIDER * width * width / STEP_OF_BYTES}u;\n" +
            listOf("WIDEN" to "blocks.0.mlp.0", "NARROW" to "blocks.0.mlp.2").joinToString("") { (name, layer) ->
                vector("${name}_SCALE", small, "$layer.scale") + vector("${name}_SHIFT", small, "$layer.shift") +
                    vector("${name}_UNITS", small, "$layer.units")
            } + vector("WIDEN_BIAS", small, "blocks.0.mlp.0.bias")
    }

    /** Keeps the weights of the layer [name] in blocks of [side] outputs by [side] inputs. */
    private fun blocked(name: String, inputs: Int, outputs: Int, side: Int = this.side) {
        val rows = trained.tensor("$name.weight", inputs * outputs)
        val across = blocksOf(inputs, side)
        // Rows and columns that are not there are zeros.
        large.add(
            "$name.weight",
            FloatArray(side * side * across * blocksOf(outputs, side)) {
                val block = it / (side * side)
                val output = side * (block / across) + it % side
                val input = side * (block % across) + it % (side * side) / side
                if (output < outputs && input < inputs) rows[output * inputs + input] else 0f
            },
        )
        small.add("$name.bias", trained.tensor("$name.bias", outputs))
    }

    /** The weights of the program that updates, in its order: the wide middle comes in parts as wide as the state. */
    private fun updating(): FloatArray = steps("blocks.0.projection", width, width) +
        (0 until if (tiling.bytes) 0 else WIDER).map { part ->
            steps("blocks.0.mlp.0", width, WIDER * width, firstOutput = part * width) +
                steps("blocks.0.mlp.2", WIDER * width, width, firstInput = part * width)
        }.fold(FloatArray(0)) { all, part -> all + part } + steps("direction_head.0", width, width)

    /** The weights of a layer for as many inputs and outputs as the state is wide, or fewer, in steps of [Staging]. */
    private fun steps(name: String, inputs: Int, outputs: Int, firstInput: Int = 0, firstOutput: Int = 0): FloatArray {
        val rows = trained.tensor("$name.weight", inputs * outputs)
        return FloatArray(Staging.INPUTS * width * blocksOf(minOf(inputs, width), Staging.INPUTS)) {
            val block = it % (Staging.INPUTS * width)
            val output = firstOutput + block % width
            val input = firstInput + it / (Staging.INPUTS * width) * Staging.INPUTS + block / width
            if (input < inputs) rows[output * inputs + input] else 0f
        }
    }

    private fun vector(name: String, store: Store, tensor: String) = "const $name: u32 = ${store.at(tensor) / BLOCK}u;\n"

    /** Tensors one after another, each from a multiple of four numbers. */
    private class Store {
        private val start = HashMap<String, Int>()
        private val sizes = HashMap<String, Int>()
        private val parts = ArrayList<FloatArray>()
        private var size = 0

        fun add(name: String, tensor: FloatArray) {
            start[name] = size
            parts.add(tensor.copyOf(BLOCK * blocksOf(tensor.size)))
            sizes[name] = parts.last().size
            size += parts.last().size
        }

        fun at(name: String): Int = start.getValue(name)

        fun has(name: String): Boolean = name in start

        fun size(name: String): Int = sizes.getValue(name)

        fun numbers(): FloatArray {
            val all = FloatArray(size)
            var at = 0
            for (part in parts) {
                part.copyInto(all, at)
                at += part.size
            }
            return all
        }
    }

    companion object {
        /** The side of a block of weights that one invocation multiplies. */
        const val BLOCK = 4

        /** The network's width is a multiple of this, so that every way to share the work comes out even. */
        private const val WIDTHS = 96

        /** How many times wider than the state the middle of a block is. */
        const val WIDER = 4

        /** Numbers that describe a vertex to the network. */
        const val FEATURES = 9
        private const val AXES = 3
        private const val HALF_BITS = 16
        private const val STEP_OF_BYTES = ByteLayer.STEP

        /** The weights of each program as one tensor, and the layers they come from with how many states wide each is. */
        private const val ENCODING = "encoding"
        private const val UPDATING = "updating"
        private val STAGED = mapOf(
            "input_encoder.0" to 1,
            "input_encoder.2" to 1,
            "blocks.0.projection" to 1,
            "blocks.0.mlp.0" to WIDER,
            "blocks.0.mlp.2" to 1,
            "direction_head.0" to 1,
        )

        /** What becomes of a layer's outputs: its activation, in the numbers the next layer reads. */
        private const val ACTIVE = "vec4<real>(silu4(sum))"
        private const val BENT = "vec4<real>(gelu4(sum))"

        /**
         * The largest number a state that the network of [trained] ends with can have. A normalised state of n numbers has
         * none larger than the root of n - 1 before its trained scale and shift: its variance is one.
         */
        fun largestState(trained: OptimizerWeights): Float {
            fun largest(name: String) = trained.tensor("output_norm.$name", trained.width).maxOf { abs(it) }
            return largest("weight") * sqrt(trained.width - 1f) + largest("bias")
        }

        /** What programs that read or write the optimizer's state start with. */
        fun stateHead(trained: OptimizerWeights): String =
            "const WIDTH: u32 = ${trained.width}u;\nconst MIN_LOG_SCALE: f32 = ${GpuOptimizer.MIN_LOG_SCALE};\n" +
                "const LARGEST_STATE: f32 = ${largestState(trained)};\n" + Shaders.STATE + Shaders.POOL_UNIT

        fun blocksOf(size: Int, side: Int = BLOCK): Int = (size + side - 1) / side

        /** The bits of [number] as a 16-bit float, rounded to the nearest, to even between two. */
        fun half(number: Float): Int {
            val bits = number.toRawBits()
            val sign = bits ushr 16 and 0x8000
            val size = bits and 0x7fffffff
            // From 65520 on a number rounds to infinity, and below half the smallest one to zero.
            return sign or if (size >= 0x477ff000) {
                0x7c00
            } else if (size < 0x33000001) {
                0
            } else {
                rounded(size)
            }
        }

        /** The number that the 16-bit float with these [bits] stands for. */
        fun whole(bits: Int): Double {
            val digits = bits and 0x3ff
            val exponent = bits ushr 10 and 0x1f
            val size = if (exponent == 0) digits * 2.0.pow(-24) else (digits + 0x400) * 2.0.pow(exponent - 25)
            return if (bits and 0x8000 != 0) -size else size
        }

        /** The bits of the 16-bit float nearest the positive 32-bit float with the bits [size]. */
        private fun rounded(size: Int): Int {
            val exponent = (size ushr 23) - 112
            val digits = size and 0x7fffff or 0x800000
            // A number too small for a full set of digits keeps fewer.
            val drop = if (exponent > 0) 13 else 14 - exponent
            val kept = (if (exponent > 0) (exponent shl 10) - 0x400 else 0) + (digits ushr drop)
            val rest = digits and (1 shl drop) - 1
            val middle = 1 shl drop - 1
            return if (rest > middle || (rest == middle && kept and 1 == 1)) kept + 1 else kept
        }
    }
}
