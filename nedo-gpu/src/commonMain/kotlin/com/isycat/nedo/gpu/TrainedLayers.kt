package com.isycat.nedo.gpu

import com.isycat.nedo.sim.OptimizerWeights
import kotlin.math.PI
import kotlin.math.exp
import kotlin.math.sqrt
import kotlin.math.tanh
import kotlin.random.Random

/**
 * The learned optimizer's large layers in 64 bits, and what each of them [reads][TrainedLayer.reads] for some made-up
 * vertices. Whoever keeps the weights in fewer digits can tell from that what rounding them usually does.
 */
internal class TrainedLayers(private val trained: OptimizerWeights) {
    private val width = trained.width
    private val wide = Layers.WIDER * width
    val encoderFirst = layer("input_encoder.0", Layers.FEATURES, width)
    val encoderSecond = layer("input_encoder.2", width, width)
    val projection = layer("blocks.0.projection", width, width, "blocks.0.norm1")
    val widen = layer("blocks.0.mlp.0", width, wide, "blocks.0.norm2")
    val narrow = layer("blocks.0.mlp.2", wide, width)
    val headFirst = layer("direction_head.0", width, width, "output_norm")
    val headSecond = layer("direction_head.2", width, AXES)

    init {
        sample()
    }

    private fun layer(name: String, inputs: Int, outputs: Int, after: String? = null) = TrainedLayer(trained, name, inputs, outputs, after)

    /** Works the network once for the made-up vertices. Each hears six others, whose gradients are as small or as large as its own. */
    private fun sample() {
        val random = Random(1)
        for (size in SIZES) {
            val own = List(SAMPLE) {
                val seen = DoubleArray(Layers.FEATURES) { size * random.nextDouble(-1.0, 1.0) }
                encoderSecond.read(bent(encoderFirst.read(seen), ::silu))
            }
            val normal = own.map(::normal)
            for (state in own) {
                val heard = List(HEARD) { normal[random.nextInt(SAMPLE)] }
                val mixed = state plus projection.read(DoubleArray(width) { i -> heard.sumOf { it[i] } / HEARD })
                val last = mixed plus narrow.read(bent(widen.read(normal(mixed)), ::gelu))
                headSecond.read(bent(headFirst.read(normal(last)), ::silu))
            }
        }
    }

    private infix fun DoubleArray.plus(other: DoubleArray) = DoubleArray(size) { this[it] + other[it] }

    private fun bent(x: DoubleArray, by: (Double) -> Double) = DoubleArray(x.size) { by(x[it]) }

    private fun normal(x: DoubleArray): DoubleArray {
        val mean = x.average()
        val by = 1.0 / sqrt(x.sumOf { (it - mean) * (it - mean) } / x.size + 1e-5)
        return bent(x) { (it - mean) * by }
    }

    companion object {
        const val AXES = 3

        /** How large the gradients are in [sample], how many vertices there are of each size, and how many each hears. */
        private val SIZES = listOf(0.0, 0.2, 0.5, 1.7)
        private const val SAMPLE = 64
        private const val HEARD = 6

        private fun silu(x: Double): Double = x / (1.0 + exp(-x))

        /** GELU to about a thousandth, which is enough for what a layer usually reads. */
        private fun gelu(x: Double): Double = 0.5 * x * (1.0 + tanh(sqrt(2.0 / PI) * (x + 0.044715 * x * x * x)))
    }
}

/**
 * A layer from [inputs] to [outputs] numbers, whose [weights] are rows of an output's each. One that reads what comes out of
 * the normalisation [after] has the scale that follows it multiplied into its weights, and the shift into its [biases].
 */
internal class TrainedLayer(trained: OptimizerWeights, name: String, val inputs: Int, val outputs: Int, after: String?) {
    val weights: FloatArray = trained.tensor("$name.weight", inputs * outputs).copyOf()
    val biases: DoubleArray = DoubleArray(outputs)

    /** What the layer has read for each made-up vertex. */
    val reads: List<DoubleArray> get() = seen
    private val seen = ArrayList<DoubleArray>()

    init {
        trained.tensor("$name.bias", outputs).forEachIndexed { i, bias -> biases[i] = bias.toDouble() }
        if (after != null) {
            val scale = trained.tensor("$after.weight", inputs)
            val shift = trained.tensor("$after.bias", inputs)
            for (i in weights.indices) {
                biases[i / inputs] += weights[i].toDouble() * shift[i % inputs]
                weights[i] *= scale[i % inputs]
            }
        }
    }

    fun of(x: DoubleArray): DoubleArray =
        DoubleArray(outputs) { output -> biases[output] + x.indices.sumOf { weights[output * inputs + it] * x[it] } }

    /** As [of], and notes [x] in [reads]. */
    fun read(x: DoubleArray): DoubleArray = of(x).also { seen.add(x) }

    /** What the layer usually reads: the mean of [reads]. */
    val usual: DoubleArray by lazy { DoubleArray(inputs) { i -> seen.sumOf { it[i] } / seen.size } }
}
