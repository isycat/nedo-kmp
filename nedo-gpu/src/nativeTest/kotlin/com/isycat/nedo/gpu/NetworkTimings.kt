package com.isycat.nedo.gpu

import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.weights.PublishedWeights
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.toKString
import platform.posix.getenv
import kotlin.math.abs
import kotlin.test.Test
import kotlin.time.DurationUnit
import kotlin.time.TimeSource

/**
 * What the network costs on the machine's own card for every way of sharing its work out, for a person to read:
 * nothing is asserted. It runs only when the environment asks, with `NEDO_TIMING=network`, on a square of
 * `NEDO_SIDE` by as many vertices (152 when not set, as many vertices as the reference's two-layers scene has).
 *
 * The time of a proposal is taken with nothing measured inside it, over many proposals handed over at once, and is the
 * middle one of a few such batches. A card left alone slows its clock down, to an eighth on an NVIDIA L4 while the next
 * programs are compiled, so it first works for a while with nobody looking. A second round, by the GPU's own clock, says
 * how that splits between the network's programs. Lines that begin `NETWORK` are the results, and [Arrangement] says what
 * their names mean.
 */
@OptIn(ExperimentalForeignApi::class)
class NetworkTimings {
    private val side = getenv("NEDO_SIDE")?.toKString()?.toInt() ?: SIDE
    private val proposals = getenv("NEDO_PROPOSALS")?.toKString()?.toInt() ?: PROPOSALS
    private val count = side * side
    private val faces = IntArray(6 * (side - 1) * (side - 1)) {
        val square = it / 6
        val corner = square / (side - 1) * side + square % (side - 1)
        corner + intArrayOf(0, 1, side, side, 1, side + 1)[it % 6]
    }
    private val positions = DoubleArray(3 * count) {
        when (it % 3) {
            0 -> SPACING * (it / 3 % side)
            1 -> SPACING * (it / 3 / side)
            else -> 0.0
        }
    }
    private val pinned = BooleanArray(count)
    private val graph = ClothModel.ofRestMesh(positions, faces, pinned = pinned).graph
    private val weights = PublishedWeights.load()

    @Test
    fun network(): GpuTestResult = gpuTest { gpu ->
        if ("network" !in getenv("NEDO_TIMING")?.toKString().orEmpty().split(',')) return@gpuTest
        println("NETWORK on ${gpu.name}, $count vertices, 16-bit floats ${gpu.halves}, workgroup memory ${gpu.workgroupMemory} bytes")
        var usual: FloatArray? = null
        for (kind in kinds(gpu)) {
            val (plain, proposed) = run(gpu, kind, proposals)
            val first = usual ?: proposed.also { usual = it }
            val apart = proposed.indices.maxOf { abs(proposed[it] - first[it]) } / first.maxOf { abs(it) }
            val lanes = if (kind is Tiling) kind.lanes(weights.width) else FUSED_LANES
            println(
                "NETWORK ${Arrangement.name(
                    kind,
                )}, $lanes lanes: $plain ms a proposal, $apart apart${withoutTraffic(gpu, kind)}${costs(gpu, kind)}",
            )
        }
    }

    /** What is left of the time where a workgroup fetches the same few weights over and over, which its GPU keeps at hand. */
    private suspend fun withoutTraffic(gpu: Gpu, kind: NetworkKind): String {
        if ((kind as? Tiling)?.staged != true) return ""
        val near = object : Gpu by gpu {
            override fun program(label: String, code: String, entry: String, slots: List<Slot>): GpuProgram =
                gpu.program(label, code.replace(NEXT_STEP, "0u"), entry, slots)
        }
        return "; ${run(near, kind, proposals).first} without the traffic of weights"
    }

    /** What each program takes by the GPU's own clock, where it can be read. */
    private suspend fun costs(gpu: Gpu, kind: NetworkKind): String {
        val clocked = clocked(gpu) ?: return ""
        run(clocked, kind, minOf(proposals, CLOCKED), batches = 1)
        return "; by the GPU's clock " + clocked.costs().joinToString { "${it.name} ${it.time / it.runs * TO_MILLISECONDS}" }
    }

    /** Every way there is, or those that `NEDO_NETWORK` names, with commas between. */
    private fun kinds(gpu: Gpu): List<NetworkKind> = asked("NEDO_NETWORK")?.split(',')?.map(Arrangement::named)
        ?: (Products.entries.map(::MatrixPrograms).filter { it.fits(weights.width, gpu) } + tilings(gpu) + listOfNotNull(Fused.takeIf { it.fits(weights.width, gpu) }))

    /** The usual shares first, then the matrix cores, then all other shares that fit this GPU. */
    private fun tilings(gpu: Gpu): List<Tiling> {
        val usual = Tiling.shares(weights.width, gpu)
        val quarter = weights.width / 4
        val shares = listOf(32, 16).filter { it <= usual.tile }.flatMap { tile ->
            listOf(2, 3).flatMap { blocks -> listOf(4, 8).map { Shares(tile, blocks, it) } }
        }.filter { it.lanes(weights.width) in maxOf(quarter, it.tile)..MOST_LANES }
        val staged = listOf(64, 32).flatMap { tile ->
            listOf(3 to 8, 3 to 4, 2 to 8, 6 to 4).map { (blocks, vertices) -> Shares(tile, blocks, vertices, staged = true) }
        }.filter { it.lanes(weights.width) in it.tile..MOST_LANES && it.fits(weights.width, gpu) }
        val together = Together.all(weights.width, gpu)
        return listOf(usual) + together + (staged - usual) + shares
    }

    /**
     * Milliseconds a proposal when [times] of them are made one after another, and what the network proposes the
     * second time, when it first uses what it remembers. Later proposals can't be compared: every rounding is carried on
     * and grows, to 4% of the step scale after five of them and to all of it after hundreds.
     */
    private suspend fun run(gpu: Gpu, kind: NetworkKind, times: Int, batches: Int = BATCHES): Pair<Double, FloatArray> {
        val scene = Scene(gpu)
        scene[SceneValue.CLOTH] = count
        scene[SceneValue.RUN] = GpuOptimizer.run(count)
        // Without a limit the step scale outgrows its floats, since the gradient stays the same whatever is proposed.
        scene[SceneValue.LOG_REACH] = 0.0
        scene.write()
        val passes = Passes(gpu, scene)
        val control = gpu.buffer("control", CONTROL)
        val optimizer = GpuOptimizer(passes, weights, pinned, graph, control, kind)
        gpu.write(optimizer.gradient, FloatArray(3 * count) { (it * STRIDE % PRIME) / PRIME.toFloat() - HALF })
        propose(gpu, optimizer, COMPARED)
        val proposed = gpu.floats(optimizer.update, 3 * count)
        optimizer.reset()
        val woken = TimeSource.Monotonic.markNow()
        do timed(gpu, optimizer, times) while (woken.elapsedNow().toDouble(DurationUnit.MILLISECONDS) < WAKING)
        (gpu as? ClockedGpu)?.on = true
        val took = List(batches) { timed(gpu, optimizer, times) }.sorted()[batches / 2]
        (gpu as? ClockedGpu)?.on = false
        optimizer.close()
        control.close()
        passes.close()
        scene.close()
        return took to proposed
    }

    /** Milliseconds a proposal when [times] of them are handed over at once. */
    private suspend fun timed(gpu: Gpu, optimizer: GpuOptimizer, times: Int): Double {
        val began = TimeSource.Monotonic.markNow()
        propose(gpu, optimizer, times)
        gpu.floats(optimizer.state, 3)
        return began.elapsedNow().toDouble(DurationUnit.MILLISECONDS) / times
    }

    private fun propose(gpu: Gpu, optimizer: GpuOptimizer, times: Int) {
        val encoder = gpu.encoder()
        repeat(times) { optimizer.propose(encoder) }
        encoder.submit()
    }

    private companion object {
        const val SIDE = 152

        /** How far a program has come in its weights: see [Staging]. */
        const val NEXT_STEP = "min(steps_taken + 1u, STEPS - 1u) * STAGE"
        const val PROPOSALS = 200
        const val BATCHES = 3

        /** Milliseconds of work before a card is taken to run at its full clock. */
        const val WAKING = 500.0
        const val COMPARED = 2
        const val CLOCKED = 50
        const val FUSED_LANES = 128
        const val SPACING = 0.01
        const val CONTROL = 32L
        const val MOST_LANES = 256
        const val STRIDE = 7919L
        const val PRIME = 10007
        const val HALF = 0.5f
        const val TO_MILLISECONDS = 1e-6
    }
}
