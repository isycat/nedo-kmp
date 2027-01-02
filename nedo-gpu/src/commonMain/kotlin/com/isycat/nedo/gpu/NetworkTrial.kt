package com.isycat.nedo.gpu

import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.sim.OptimizerWeights
import kotlin.coroutines.resume
import kotlin.coroutines.suspendCoroutine
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.TimeSource

/**
 * Finds out which way of working the network is fastest on the GPU at hand, by trying each on the cloth that is to be
 * simulated. Which it is can't be told from what a GPU says of itself: the order differs from one maker, and one
 * generation, to the next.
 */
internal class NetworkTrial(private val gpu: Gpu, private val weights: OptimizerWeights, private val model: ClothModel) {
    /**
     * The usual way, or another that took less than [CLEARLY] of its time. Each is tried [ROUNDS] times in turns, so that a
     * GPU that speeds up or is wanted elsewhere treats them alike, and its best time counts.
     */
    suspend fun fastest(kinds: List<NetworkKind> = kinds(weights.width, gpu)): NetworkKind {
        if (kinds.size == 1) return kinds.first()
        val scene = Scene(gpu)
        scene[SceneValue.CLOTH] = model.vertexCount
        scene[SceneValue.RUN] = GpuOptimizer.run(model.vertexCount)
        scene.write()
        val passes = Passes(gpu, scene)
        val control = gpu.buffer("control", CONTROL)
        val gradient = FloatArray(3 * model.vertexCount) { (it * STRIDE % PRIME) / PRIME.toFloat() - HALF }
        val optimizers = kinds.map { kind ->
            GpuOptimizer(passes, weights, model.pinned, model.graph, control, kind).also { gpu.write(it.gradient, gradient) }
        }
        // The first time also compiles the programs, and wakes the GPU.
        optimizers.forEach { timed(it, 1) }
        // The way to the GPU and back, long in a browser, is in every time: enough proposals make little of it.
        val few = optimizers.minOf { timed(it, FEW) }
        val proposals = (ENOUGH / (few / FEW)).toInt().coerceIn(FEW, MANY)
        val best = MutableList(kinds.size) { Duration.INFINITE }
        repeat(ROUNDS) {
            for ((index, optimizer) in optimizers.withIndex()) best[index] = minOf(best[index], timed(optimizer, proposals))
        }
        optimizers.forEach { it.close() }
        control.close()
        passes.close()
        scene.close()
        return chosen(kinds, best)
    }

    /** How long some proposals take, handed over at once. */
    private suspend fun timed(optimizer: GpuOptimizer, proposals: Int): Duration {
        val began = TimeSource.Monotonic.markNow()
        val encoder = gpu.encoder()
        repeat(proposals) { optimizer.propose(encoder) }
        encoder.submit()
        suspendCoroutine { waiting -> gpu.read(optimizer.state, 1) { waiting.resume(it) } }
        return began.elapsedNow()
    }

    companion object {
        /** Proposals handed over at once: as many as take [ENOUGH], within these. */
        private const val FEW = 5
        private const val MANY = 100
        private val ENOUGH = 30.milliseconds
        private const val ROUNDS = 3

        /** Times closer than this share of each other say nothing. */
        private const val CLEARLY = 0.9
        private const val CONTROL = 32L
        private const val STRIDE = 7919L
        private const val PRIME = 10007
        private const val HALF = 0.5f

        /**
         * The ways worth trying on [gpu], for a state [width] numbers wide, the usual one first. On a processor that stands in
         * for a GPU that one is all: a trial would take seconds there. Through CUDA there is but one that is made ahead of time.
         */
        fun kinds(width: Int, gpu: Gpu): List<NetworkKind> {
            val usual = listOf(NetworkKind.of(width, gpu))
            if (gpu.onProcessor || Fused.fits(width, gpu)) return usual
            val shares = Tiling.shares(width, gpu)
            // Without the weights fetched into the memory a workgroup shares: where that memory is slow, this is the faster.
            val direct = Shares(shares.tile, shares.blocks, shares.tile / 4, shares.sums)
            val bytes = Tiling.bytes(width, gpu).takeIf { gpu.matrixCores.isEmpty() && gpu.multiplies.isEmpty() }
            return (
                usual + MatrixPrograms.all(
                    width,
                    gpu,
                ) + Together.all(width, gpu).take(1) + shares + direct + listOfNotNull(bytes)
                ).distinct()
        }

        /** The one of [kinds] to use when they took [times]. */
        fun chosen(kinds: List<NetworkKind>, times: List<Duration>): NetworkKind {
            val fastest = times.indices.minBy { times[it] }
            return if (times[fastest] < times.first() * CLEARLY) kinds[fastest] else kinds.first()
        }
    }
}
