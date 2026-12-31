package com.isycat.nedo.sim

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * What the optimizer remembers from its previous iteration.
 *
 * @property lastGradient the energy gradient it last read, three numbers per vertex, zero on pinned vertices.
 * @property lastUpdate the step that was last taken, after truncation, three numbers per vertex.
 * @property logScale the logarithm of the current step scale along x, y and z, shared by the whole mesh.
 */
public class History(vertexCount: Int, initialScale: Double) {
    public val lastGradient: DoubleArray = DoubleArray(3 * vertexCount)
    public val lastUpdate: DoubleArray = DoubleArray(3 * vertexCount)
    public val logScale: DoubleArray = DoubleArray(3) { ln(initialScale) }
}

/**
 * The Neural Deformable Optimizer's network: it reads the energy gradient at every vertex and proposes a step.
 *
 * Each vertex is described by nine numbers: its gradient, its previous gradient and its previous step. They pass through
 * an encoder, one exchange with the vertex's neighbours and a small network, which give a direction per vertex. The mean
 * over all vertices gives a change to the step scale, three numbers shared by the mesh.
 *
 * Ported from `nedo/nn/network.py` of the NeDO reference (Apache 2.0, see third-party/nedo). One proposal costs
 * O(V * width²) for V vertices.
 */
public class LearnedOptimizer(weights: OptimizerWeights) {
    public val width: Int = weights.width
    public val initialScale: Double = weights.initialScale

    private val encoder0 = Linear(weights, "input_encoder.0", FEATURES, width)
    private val encoder2 = Linear(weights, "input_encoder.2", width, width)
    private val blocks = List(weights.depth) { Block(weights, "blocks.$it", width) }
    private val outputNorm = Norm(weights, "output_norm", width)
    private val direction0 = Linear(weights, "direction_head.0", width, width)
    private val direction2 = Linear(weights, "direction_head.2", width, 3)
    private val scale0 = Linear(weights, "scale_head.0", width, width)
    private val scale2 = Linear(weights, "scale_head.2", width, 3)

    private var hidden = DoubleArray(0)
    private var normed = DoubleArray(0)
    private var features = DoubleArray(0)
    private val wide = DoubleArray(4 * width)
    private val row = DoubleArray(width)
    private val mean = DoubleArray(width)
    private val pooled = DoubleArray(width)
    private val three = DoubleArray(3)

    /**
     * Proposes a step from [gradient] and [history], writes it to [update], and moves [history] on: it then holds this
     * gradient, this proposal and the new step scale. The caller replaces `lastUpdate` with the step actually taken.
     *
     * @param graph for each vertex, the vertices it listens to, itself included.
     * @param trace when given, receives the features, 9 per vertex, for tests.
     */
    public fun propose(
        gradient: DoubleArray,
        history: History,
        pinned: BooleanArray,
        graph: IntRows,
        update: DoubleArray,
        trace: DoubleArray? = null,
    ) {
        val count = pinned.size
        if (hidden.size != count * width) {
            hidden = DoubleArray(count * width)
            normed = DoubleArray(count * width)
            features = DoubleArray(count * FEATURES)
        }
        describe(gradient, history, pinned)
        trace?.let { features.copyInto(it) }
        for (v in 0 until count) {
            encoder0.apply(features, v * FEATURES, row, 0)
            for (i in 0 until width) row[i] = silu(row[i])
            encoder2.apply(row, 0, hidden, v * width)
        }
        for (block in blocks) block.apply(count, graph)
        readOut(count, update)
        for (axis in 0 until 3) {
            val change = 2.0 * tanh(three[axis] / 2.0) - 1.0
            history.logScale[axis] = max(history.logScale[axis] + change, MIN_LOG_SCALE)
        }
        for (v in 0 until count) {
            for (axis in 0 until 3) {
                val i = 3 * v + axis
                update[i] = exp(history.logScale[axis]) * tanh(update[i])
                history.lastUpdate[i] = update[i]
                history.lastGradient[i] = if (pinned[v]) 0.0 else gradient[i]
            }
        }
    }

    /** From the hidden states: each vertex's raw direction into [update], and the raw change of scale into [three]. */
    private fun readOut(count: Int, update: DoubleArray) {
        pooled.fill(0.0)
        for (v in 0 until count) {
            outputNorm.apply(hidden, v * width, normed, v * width)
            for (i in 0 until width) pooled[i] += normed[v * width + i]
            direction0.apply(normed, v * width, row, 0)
            for (i in 0 until width) row[i] = silu(row[i])
            direction2.apply(row, 0, update, 3 * v)
        }
        for (i in 0 until width) pooled[i] /= count
        scale0.apply(pooled, 0, row, 0)
        for (i in 0 until width) row[i] = silu(row[i])
        scale2.apply(row, 0, three, 0)
    }

    /** The nine numbers per vertex. Gradients are scaled by their root mean square over the free vertices. */
    private fun describe(gradient: DoubleArray, history: History, pinned: BooleanArray) {
        val count = pinned.size
        var peak = 0.0
        var free = 0
        for (v in 0 until count) {
            if (pinned[v]) continue
            free++
            peak = max(peak, maxAbs(gradient[3 * v], gradient[3 * v + 1], gradient[3 * v + 2]))
        }
        val divisor = if (peak > 0.0) peak else 1.0
        var squares = 0.0
        for (v in 0 until count) {
            if (pinned[v]) continue
            for (axis in 0 until 3) {
                val scaled = gradient[3 * v + axis] / divisor
                squares += scaled * scaled
            }
        }
        val rms = max(peak * sqrt(max(squares / max(3 * free, 1), TINY)), TINY)
        for (v in 0 until count) {
            for (axis in 0 until 3) {
                val i = 3 * v + axis
                val f = FEATURES * v + axis
                if (pinned[v]) {
                    features[f] = 0.0
                    features[f + 3] = 0.0
                    features[f + 6] = 0.0
                } else {
                    features[f] = softClip(gradient[i] / rms)
                    features[f + 3] = softClip(history.lastGradient[i] / rms)
                    features[f + 6] = softClip(history.lastUpdate[i] / max(exp(history.logScale[axis]), TINY))
                }
            }
        }
    }

    private inner class Block(weights: OptimizerWeights, name: String, width: Int) {
        private val norm1 = Norm(weights, "$name.norm1", width)
        private val projection = Linear(weights, "$name.projection", width, width)
        private val norm2 = Norm(weights, "$name.norm2", width)
        private val mlp0 = Linear(weights, "$name.mlp.0", width, 4 * width)
        private val mlp2 = Linear(weights, "$name.mlp.2", 4 * width, width)

        fun apply(count: Int, graph: IntRows) {
            for (v in 0 until count) norm1.apply(hidden, v * width, normed, v * width)
            for (v in 0 until count) {
                mean.fill(0.0)
                val from = graph.start[v]
                val to = graph.start[v + 1]
                for (n in from until to) {
                    val base = graph.items[n] * width
                    for (i in 0 until width) mean[i] += normed[base + i]
                }
                if (to > from) for (i in 0 until width) mean[i] /= (to - from)
                projection.apply(mean, 0, row, 0)
                for (i in 0 until width) hidden[v * width + i] += row[i]
            }
            for (v in 0 until count) {
                norm2.apply(hidden, v * width, row, 0)
                mlp0.apply(row, 0, wide, 0)
                for (i in 0 until 4 * width) wide[i] = gelu(wide[i])
                mlp2.apply(wide, 0, row, 0)
                for (i in 0 until width) hidden[v * width + i] += row[i]
            }
        }
    }

    internal companion object {
        const val FEATURES = 9

        /** The step scale never falls below e to this power. */
        const val MIN_LOG_SCALE = -20.0

        /** The smallest normal 32-bit float, which the reference divides by instead of zero. */
        const val TINY = 1.17549435e-38

        fun softClip(value: Double): Double = 10.0 * tanh(value / 10.0)

        fun silu(x: Double): Double = x / (1.0 + exp(-x))

        /** x times the normal distribution's share below x. */
        fun gelu(x: Double): Double = 0.5 * x * erfc(-x / sqrt(2.0))

        /**
         * The complementary error function, to about 1e-15: a power series near zero, a continued fraction beyond.
         */
        fun erfc(x: Double): Double {
            val a = abs(x)
            val value = if (a < SERIES_LIMIT) {
                // erf(a) = 2/sqrt(pi) * exp(-a²) * sum of 2^n a^(2n+1) / (1*3*...*(2n+1)), every term positive.
                var term = a
                var sum = a
                var n = 0
                while (term > sum * 1e-17) {
                    n++
                    term *= 2.0 * a * a / (2 * n + 1)
                    sum += term
                }
                1.0 - 2.0 / sqrt(PI) * exp(-a * a) * sum
            } else {
                // erfc(a) = exp(-a²)/sqrt(pi) / (a + 1/2 / (a + 1 / (a + 3/2 / (a + ...)))), from the bottom up.
                var fraction = a
                for (k in CONTINUED_TERMS downTo 1) fraction = a + 0.5 * k / fraction
                exp(-a * a) / sqrt(PI) / fraction
            }
            return if (x >= 0.0) value else 2.0 - value
        }

        private const val SERIES_LIMIT = 2.5
        private const val CONTINUED_TERMS = 60
    }
}

/** `out = weight * in + bias`, with the weight stored by rows. */
internal class Linear(weights: OptimizerWeights, name: String, private val inputs: Int, private val outputs: Int) {
    private val weight = DoubleArray(inputs * outputs)
    private val bias = DoubleArray(outputs)

    init {
        val w = weights.tensor("$name.weight", inputs * outputs)
        val b = weights.tensor("$name.bias", outputs)
        for (i in weight.indices) weight[i] = w[i].toDouble()
        for (i in bias.indices) bias[i] = b[i].toDouble()
    }

    fun apply(input: DoubleArray, inputAt: Int, output: DoubleArray, outputAt: Int) {
        var w = 0
        for (o in 0 until outputs) {
            var sum = bias[o]
            for (i in 0 until inputs) sum += weight[w++] * input[inputAt + i]
            output[outputAt + o] = sum
        }
    }
}

/** Layer normalisation: zero mean and unit variance across one vertex's hidden state, then a trained scale and shift. */
internal class Norm(weights: OptimizerWeights, name: String, private val width: Int) {
    private val scale = DoubleArray(width)
    private val shift = DoubleArray(width)

    init {
        val w = weights.tensor("$name.weight", width)
        val b = weights.tensor("$name.bias", width)
        for (i in 0 until width) {
            scale[i] = w[i].toDouble()
            shift[i] = b[i].toDouble()
        }
    }

    fun apply(input: DoubleArray, inputAt: Int, output: DoubleArray, outputAt: Int) {
        var mean = 0.0
        for (i in 0 until width) mean += input[inputAt + i]
        mean /= width
        var variance = 0.0
        for (i in 0 until width) variance += (input[inputAt + i] - mean) * (input[inputAt + i] - mean)
        val inverse = 1.0 / sqrt(variance / width + EPSILON)
        for (i in 0 until width) output[outputAt + i] = (input[inputAt + i] - mean) * inverse * scale[i] + shift[i]
    }

    private companion object {
        const val EPSILON = 1e-5
    }
}
