package com.isycat.nedo.gpu

import kotlin.math.max
import kotlin.math.sqrt

/**
 * Where a recorded body is at any time: on the straight way between the two poses recorded nearest to it, as the NeDO
 * reference places it. Before its first pose and after its last it stands still.
 *
 * @param poses the recorded poses one after another, three coordinates per vertex, m.
 * @param times when each was recorded, s, in rising order. Time counts from the first.
 */
internal class Motion(val poses: FloatArray, private val times: DoubleArray) {
    /** Numbers per pose. */
    private val size = poses.size / times.size
    val vertexCount: Int = size / 3
    val length: Double = times.last() - times.first()

    /** How far the vertex that goes furthest goes between each pose and the next, m. */
    private val strides = DoubleArray(times.size - 1) { pose ->
        (0 until vertexCount).maxOf { v ->
            var squared = 0.0
            for (i in pose * size + 3 * v until pose * size + 3 * v + 3) {
                val way = poses[i + size].toDouble() - poses[i]
                squared += way * way
            }
            squared
        }.let { sqrt(it) }
    }

    /** How much the speed of the vertex that changes it most changes at each pose, m/s. The body stands still before the first. */
    private val jolts = DoubleArray(times.size) { pose ->
        fun speed(after: Int, i: Int) = if (after < 0 ||
            after > times.size - 2
        ) {
            0.0
        } else {
            (poses[(after + 1) * size + i].toDouble() - poses[after * size + i]) /
                (times[after + 1] - times[after])
        }
        furthest(DoubleArray(size) { speed(pose, it) - speed(pose - 1, it) })
    }

    init {
        require(poses.size == 3 * vertexCount * times.size) { "${poses.size} coordinates are not ${times.size} poses" }
    }

    /** The pose before [time], and what share of the way to the next has been gone. */
    fun between(time: Double): Pair<Int, Double> {
        if (times.size == 1) return 0 to 0.0
        val now = times.first() + time
        val pose = (times.indexOfFirst { it > now }.let { if (it < 0) times.size else it } - 1).coerceIn(0, times.size - 2)
        val span = times[pose + 1] - times[pose]
        return pose to if (span <= 0.0) 0.0 else ((now - times[pose]) / span).coerceIn(0.0, 1.0)
    }

    fun at(time: Double): DoubleArray {
        val (pose, share) = between(time)
        return DoubleArray(size) {
            val from = poses[pose * size + it].toDouble()
            if (share == 0.0) from else from + share * (poses[(pose + 1) * size + it] - from)
        }
    }

    /**
     * How much further or in which other way any vertex goes from the time [from] to the time [to] than in as long before, m, at
     * most. Where the speed changes at a pose, both the step that begins there and the one that goes over it may have it.
     */
    fun jolt(from: Double, to: Double): Double {
        val begins = times.first() + from - (to - from) * NEARLY
        val ends = times.first() + to - (to - from) * (1 - NEARLY)
        return (to - from) * times.indices.sumOf { if (times[it] > begins && times[it] < ends) jolts[it] else 0.0 }
    }

    /** No vertex goes further than this from the time [from] to the time [to], m: exact between two poses. */
    fun stride(from: Double, to: Double): Double {
        val (first, begun) = between(from)
        val (last, ended) = between(to)
        return strides.indices.sumOf {
            strides[it] *
                max(
                    0.0,
                    (
                        if (it <
                            last
                        ) {
                            1.0
                        } else if (it == last) {
                            ended
                        } else {
                            0.0
                        }
                        ) - (
                        if (it < first) {
                            1.0
                        } else if (it == first) {
                            begun
                        } else {
                            0.0
                        }
                        ),
                )
        }
    }

    private companion object {
        /** A pose this share of a step early still counts to the step: times are rounded. */
        const val NEARLY = 0.99
    }
}

/** The length of the longest of the [ways], three numbers each. */
internal fun furthest(ways: DoubleArray): Double =
    sqrt((ways.indices step 3).maxOfOrNull { ways[it] * ways[it] + ways[it + 1] * ways[it + 1] + ways[it + 2] * ways[it + 2] } ?: 0.0)

/**
 * Moves [body] as [motion] has it, on the GPU, which is given all recorded poses once: O(vertices x poses) memory.
 *
 * @param positions where everything is when a step begins, the body from [offset] bytes on. Null when the solve carries the body,
 * and knows best where that is.
 */
internal class GpuMotion(
    make: Passes,
    private val motion: Motion,
    private val body: GpuBody,
    private val positions: GpuBuffer?,
    private val offset: Long,
) : AutoCloseable {
    private val gpu = make.gpu
    private val recorded = gpu.buffer("recorded poses", 4L * motion.poses.size)
    private val moment = gpu.buffer("moment", 12L)
    private val place = make.pass(Shaders.MOTION, "motion", motion.vertexCount, "rrw", recorded, moment, body.pose)

    /** The time the body was last placed at, s. */
    private var now = Double.NaN

    init {
        gpu.write(recorded, motion.poses)
    }

    /**
     * Records the body going, during the step recorded next into [encoder], from where it is at the time [from] to where
     * it is at the time [to], s. The steps recorded before must have been submitted.
     */
    fun move(encoder: GpuEncoder, from: Double, to: Double) {
        if (now != from && positions != null) {
            // The first step, or one taken again: otherwise the last step has left the body where this one begins.
            val back = gpu.encoder()
            place(back, from)
            back.copy(body.pose, positions, body.pose.bytes, toOffset = offset)
            back.submit()
        }
        place(encoder, to)
        body.moved(motion.stride(from, to), motion.jolt(from, to))
        now = to
    }

    private fun place(encoder: GpuEncoder, time: Double) {
        val (pose, share) = motion.between(time)
        val next = if (share > 0.0) pose + 1 else pose
        gpu.write(moment, intArrayOf(pose * motion.vertexCount, next * motion.vertexCount, share.toFloat().toRawBits()))
        place.run(encoder)
    }

    override fun close(): Unit = listOf(recorded, moment).forEach { it.close() }
}
