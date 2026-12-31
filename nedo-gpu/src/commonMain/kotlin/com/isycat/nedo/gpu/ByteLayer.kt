package com.isycat.nedo.gpu

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.round
import kotlin.math.sqrt

/**
 * [layer] in whole numbers from -[MOST] to [MOST], of which a GPU multiplies and adds up four in one step, where it takes
 * at least two for four 16-bit floats.
 *
 * What the layer reads is worked in [PART] inputs at a time, and each part of each vertex has a unit of its own: the
 * largest of its numbers comes to [MOST]. Every input is taken from its usual value first, and measured in the root of its
 * usual spread: what is left is small, and rounds finely. A row of weights has a unit for each part too. The biases make up
 * for what all that leaves out, and for what the rounding usually does.
 *
 * @param fine keeps the weights in 16 bits, a high and a low byte each, of which bytes.wgsl takes
 * the low one for the mean of some vertices only. The layer that ends in the state cannot do without.
 */
internal class ByteLayer(private val layer: TrainedLayer, private val fine: Boolean) {
    private val inputs = layer.inputs
    private val outputs = layer.outputs
    private val parts = inputs / PART
    private val largest = if (fine) MOST * HIGH else MOST

    /** What each input is multiplied by, and what is then added, before it is rounded. */
    val scale: FloatArray
    val shift: FloatArray

    /** The unit of the weights of every output, one part of the inputs after the other. */
    val units: FloatArray = FloatArray(parts * outputs)
    val biases: FloatArray

    /** The weights in their units, by rows of an output's each. */
    private val whole = IntArray(inputs * outputs)

    init {
        require(inputs % PART == 0 && outputs % PART == 0) { "$inputs inputs and $outputs outputs are not worked $PART at a time" }
        val spread = DoubleArray(inputs) { i ->
            sqrt(layer.reads.sumOf { (it[i] - layer.usual[i]).pow(2) } / layer.reads.size)
        }
        scale = FloatArray(inputs) { (1.0 / sqrt(max(spread[it], LEAST_SPREAD))).toFloat() }
        shift = FloatArray(inputs) { (-layer.usual[it] * scale[it]).toFloat() }
        if (fine) roundEach() else round()
        val usual = layer.of(layer.usual)
        val lost = DoubleArray(outputs)
        for (x in layer.reads) {
            val exact = layer.of(x)
            val rounded = sums(x)
            for (output in 0 until outputs) lost[output] += exact[output] - usual[output] - rounded[output]
        }
        biases = FloatArray(outputs) { (usual[it] + lost[it] / layer.reads.size).toFloat() }
    }

    /**
     * Rounds the weights one input after the other. What an output loses by one of them, the weights still to be rounded make
     * up for, as far as the inputs of the made-up vertices go together: this is GPTQ (Frantar and others, 2022, "GPTQ:
     * Accurate Post-Training Quantization for Generative Pre-trained Transformers"). The inputs that vary most come first.
     */
    private fun round() {
        val together = together()
        val order = (0 until inputs).sortedByDescending { together[it][it] }.toIntArray()
        val makeUp = makeUp(together, order)
        for (output in 0 until outputs) {
            val weights = DoubleArray(inputs) { layer.weights[output * inputs + order[it]].toDouble() / scale[order[it]] }
            measure(output) { layer.weights[output * inputs + it].toDouble() / scale[it] }
            for (j in 0 until inputs) {
                val unit = units[order[j] / PART * outputs + output].toDouble()
                val rounded = inUnits(weights[j], unit, largest)
                whole[output * inputs + order[j]] = rounded
                val lost = weights[j] - rounded * unit
                val row = makeUp[j]
                for (k in j + 1 until inputs) weights[k] -= lost * row[k]
            }
        }
    }

    /** Sets the units of an [output] for the [weight] of each input. */
    private fun measure(output: Int, weight: (Int) -> Double) {
        for (part in 0 until parts) {
            val top = (part * PART until (part + 1) * PART).maxOf { abs(weight(it)) }
            units[part * outputs + output] = (max(top, LEAST_UNIT) / largest).toFloat()
        }
    }

    /** Rounds every weight by itself. */
    private fun roundEach() {
        for (output in 0 until outputs) {
            val weight = { input: Int -> layer.weights[output * inputs + input].toDouble() / scale[input] }
            measure(output, weight)
            for (input in 0 until inputs) {
                whole[output * inputs + input] = inUnits(weight(input), units[input / PART * outputs + output].toDouble(), largest)
            }
        }
    }

    /** The mean product of every two inputs as they are rounded, with what rounding them adds to each and a little more. */
    private fun together(): Array<DoubleArray> {
        val sums = Array(inputs) { DoubleArray(inputs) }
        for (x in layer.reads) {
            val read = DoubleArray(inputs) { x[it] * scale[it] + shift[it] }
            val coarse = DoubleArray(parts) { part -> (0 until PART).maxOf { abs(read[part * PART + it]) } / MOST }
            for (i in 0 until inputs) {
                val row = sums[i]
                for (j in 0..i) row[j] += read[i] * read[j]
                // A number rounded to whole units is off by a twelfth of a unit's square in the mean square.
                row[i] += coarse[i / PART] * coarse[i / PART] / 12
            }
        }
        val more = MORE * sums.indices.sumOf { sums[it][it] } / inputs
        for (i in 0 until inputs) {
            sums[i][i] += more
            for (j in 0 until i) sums[j][i] = sums[i][j]
        }
        return sums
    }

    /**
     * For each input in [order], how much of what its weight loses is taken from the weight of every later one, so that the
     * outputs lose least: the rows of the upper triangular root of the inverse of [together], over their diagonal.
     */
    private fun makeUp(together: Array<DoubleArray>, order: IntArray): Array<DoubleArray> {
        // [together] is `root` times its transpose, with a root that is upper triangular too: worked from the last row up.
        val root = Array(inputs) { DoubleArray(inputs) }
        for (j in inputs - 1 downTo 0) {
            for (i in j downTo 0) {
                var sum = together[order[i]][order[j]]
                for (k in j + 1 until inputs) sum -= root[i][k] * root[j][k]
                root[i][j] = if (i == j) sqrt(sum) else sum / root[j][j]
            }
        }
        // Its inverse row by row from the last one, each over its diagonal, which is one over the root's.
        val inverse = Array(inputs) { DoubleArray(inputs) }
        for (i in inputs - 1 downTo 0) {
            val row = inverse[i]
            for (k in i + 1 until inputs) {
                val by = root[i][k] / root[k][k]
                val later = inverse[k]
                row[k] -= by
                for (l in k + 1 until inputs) row[l] -= by * later[l]
            }
        }
        return inverse
    }

    private fun inUnits(number: Double, unit: Double, most: Double): Int = round(number / unit).coerceIn(-most, most).toInt()

    /** What bytes.wgsl comes to for the inputs [x], but for the biases. */
    private fun sums(x: DoubleArray): DoubleArray {
        val sums = DoubleArray(outputs)
        for (part in 0 until parts) {
            val read = DoubleArray(PART) { x[part * PART + it] * scale[part * PART + it] + shift[part * PART + it] }
            val unit = max(read.maxOf { abs(it) }, LEAST_UNIT) / MOST
            val bytes = IntArray(PART) { inUnits(read[it], unit, MOST) }
            for (output in 0 until outputs) {
                val first = output * inputs + part * PART
                sums[output] += bytes.indices.sumOf { whole[first + it] * bytes[it] }.toDouble() * unit * units[part * outputs + output]
            }
        }
        return sums
    }

    /**
     * The weights for the outputs from [first] on, as many as a part has, by one [part] of the inputs: for every [STEP]
     * inputs a vector of four numbers for each output, with four weights in each number. Every fourth output comes first, then
     * every one after those, so that invocations next to each other read a run of them. Where
     * [fine], the high bytes for a step's inputs come before the low ones.
     */
    fun packed(first: Int, part: Int): IntArray = IntArray(PART * PART / BYTES * if (fine) 2 else 1) {
        val run = it / (PART * STEP / BYTES)
        val step = if (fine) run / 2 else run
        val vector = it / (STEP / BYTES) % PART
        val output = first + vector % (PART / BYTES) * BYTES + vector / (PART / BYTES)
        val input = part * PART + step * STEP + it % (STEP / BYTES) * BYTES
        (0 until BYTES).fold(0) { bits, i ->
            bits or
                ((byte(whole[output * inputs + input + i], low = fine && run % 2 == 1) and 0xff) shl (8 * i))
        }
    }

    /** One byte of a weight: 256 times the high one and the low one, which may be negative, make a [fine] one. */
    private fun byte(weight: Int, low: Boolean): Int {
        if (!fine) return weight
        val high = (weight + HIGH / 2) shr 8
        return if (low) weight - high * HIGH else high
    }

    companion object {
        /** Inputs with one unit, as many as the state is wide: the wide middle is worked that much at a time. */
        const val PART = 96

        /** Inputs for which an output's weights lie in one vector. */
        const val STEP = 16
        private const val BYTES = 4

        /** What a high byte counts for. */
        private const val HIGH = 256
        private const val MOST = 127.0
        private const val LEAST_SPREAD = 1e-4
        private const val LEAST_UNIT = 1e-20

        /** What is added to every input's mean square, as a share of their mean, so that rounding does not lean on chance. */
        private const val MORE = 0.01
    }
}
