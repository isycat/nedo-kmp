package com.isycat.nedo.gpu

import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.sim.History
import com.isycat.nedo.sim.LearnedOptimizer
import com.isycat.nedo.weights.PublishedWeights
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.sqrt
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class GpuOptimizerTest {
    /** A strip of triangles, with gradients of very different sizes and two pinned vertices. */
    private val count = 700
    private val faces = IntArray(3 * (count - 2)) { if (it % 3 == 0) it / 3 else it / 3 + it % 3 }
    private val pinned = BooleanArray(count) { it == 0 || it == 5 }
    private val positions = DoubleArray(3 * count) {
        if (it % 3 == 0) {
            0.01 * (it / 3)
        } else if (it % 3 == 1) {
            0.01 * (it / 3 % 2)
        } else {
            0.0
        }
    }
    private val graph = ClothModel.ofRestMesh(positions, faces, pinned = pinned).graph

    @Test
    fun theNetworkOnTheGpuProposesWhatTheNetworkOnTheProcessorDoes(): GpuTestResult = gpuTest { gpu ->
        // 32-bit floats on the GPU against 64-bit on the processor, through some hundred thousand multiplications.
        val apart = apart(object : Gpu by gpu {
            override val halves = false
        })
        assertTrue(apart < 1e-3, "the proposals differ by $apart of the step scale")
    }

    @Test
    fun theNetworkInHalfFloatsProposesNearlyTheSame(): GpuTestResult = gpuTest { gpu ->
        if (!gpu.halves) return@gpuTest println("this GPU has no 16-bit floats")
        val apart = apart(gpu, Tiling.shares(PublishedWeights.load().width, gpu).copy(sums = "f32"))
        assertTrue(apart < 2e-2, "the proposals differ by $apart of the step scale")
        val fetched = apart(gpu, Shares(32, blocks = 3, vertices = 8))
        assertTrue(fetched < 2e-2, "with weights fetched by each invocation the proposals differ by $fetched of the step scale")
        val shorter = apart(gpu, Tiling.shares(PublishedWeights.load().width, gpu))
        // What sums of 16 bits lose depends on how the GPU's compiler orders them: 0.034 on Mesa's lavapipe, 0.061 on Metal.
        assertTrue(shorter < 8e-2, "with sums of 16 bits the proposals differ by $shorter of the step scale")
    }

    @Test
    fun howTheWorkIsSharedOutDoesNotChangeTheProposals(): GpuTestResult = gpuTest { gpu ->
        val whole = object : Gpu by gpu {
            override val halves = false
        }
        for (tiling in listOf(
            Shares(16, blocks = 1, vertices = 2),
            Shares(16, blocks = 2, vertices = 4),
            Shares(8, blocks = 3, vertices = 1),
            Shares(16, blocks = 2, vertices = 4, staged = true),
            Shares(8, blocks = 3, vertices = 1, staged = true),
        )) {
            val apart = apart(whole, tiling)
            assertTrue(apart < 1e-3, "with $tiling the proposals differ by $apart of the step scale")
        }
    }

    @Test
    fun theNetworkWithItsMiddleInBytesProposesNearlyTheSame(): GpuTestResult = gpuTest { gpu ->
        val width = PublishedWeights.load().width
        val tiling = Tiling.bytes(width, gpu) ?: return@gpuTest println("this GPU does not multiply bytes")
        val whole = object : Gpu by gpu {
            override val halves = false
        }
        for (other in listOf(tiling.copy(tile = 16, vertices = 2, sums = "f32"), Shares(8, blocks = 3, vertices = 2, bytes = true))) {
            if (!other.fits(width, whole)) continue
            val apart = apart(whole, other)
            assertTrue(apart < BYTES_APART, "with $other the proposals differ by $apart of the step scale")
        }
        val usual = apart(gpu, tiling)
        assertTrue(usual < BYTES_APART, "with sums of 16 bits the proposals differ by $usual of the step scale")
    }

    /** What the matrix cores are asked to do, done without them, so that every GPU can check the rest. */
    @Test
    fun theNetworkForMatrixCoresProposesNearlyTheSame(): GpuTestResult = gpuTest { gpu ->
        if (!gpu.halves) return@gpuTest println("this GPU has no 16-bit floats")
        for (tiling in listOf(16, 32).map { Together(16, WithoutCores(it)) }) {
            val apart = apart(gpu, tiling)
            assertTrue(apart < 5e-2, "with $tiling the proposals differ by $apart of the step scale")
        }
    }

    @Test
    fun matrixCoresProposeNearlyTheSame(): GpuTestResult = gpuTest { gpu ->
        if (gpu.matrixCores.isEmpty()) return@gpuTest println("this GPU has no matrix cores")
        for (tiling in Together.all(PublishedWeights.load().width, gpu)) {
            val apart = apart(gpu, tiling)
            assertTrue(apart < 5e-2, "with $tiling the proposals differ by $apart of the step scale")
        }
    }

    /** For proof only, with `NEDO_GPU=rtx`: the library has no use for it. */
    @Test
    fun theNetworkKeptInRegistersProposesNearlyTheSame(): GpuTestResult = gpuTest { gpu ->
        val kind = MatrixPrograms(Products.NVIDIA)
        if (!kind.fits(PublishedWeights.load().width, gpu)) return@gpuTest println("this GPU is not opened with NVIDIA's extension")
        val apart = apart(gpu, kind)
        println("kept in registers the proposals differ by $apart of the step scale")
        assertTrue(apart < 2e-2, "the proposals differ by $apart of the step scale")
    }

    @Test
    fun theProgramsForAnyMakersMatrixCoresProposeNearlyTheSame(): GpuTestResult = gpuTest { gpu ->
        val kinds = MatrixPrograms.all(PublishedWeights.load().width, gpu)
        if (kinds.isEmpty()) return@gpuTest println("this GPU has no matrix cores for the programs made ahead of time")
        for (kind in kinds) {
            val apart = apart(gpu, kind)
            assertTrue(apart < 2e-2, "with $kind the proposals differ by $apart of the step scale")
        }
    }

    /** The reference's own programs, which the CUDA path alone can run. */
    @Test
    fun theNetworkOfTheReferenceProposesNearlyTheSame(): GpuTestResult = gpuTest { gpu ->
        if (!gpu.runsFused) return@gpuTest println("this GPU is not reached through CUDA")
        for (kind in listOf(Fused, FusedBy(2), FusedBy(4))) {
            val apart = apart(gpu, kind)
            println("${Arrangement.name(kind)}: the proposals differ by $apart of the step scale")
            assertTrue(apart < 2e-2, "with ${Arrangement.name(kind)} the proposals differ by $apart of the step scale")
        }
    }

    @Test
    fun halfFloatsAreRoundedToTheNearest() {
        val halves = mapOf(
            0f to 0, 1f to 0x3c00, -2f to 0xc000, 65504f to 0x7bff, 0.1f to 0x2e66, 1f + 1f / 2048 to 0x3c00,
            1f + 3f / 2048 to 0x3c02, 5.9604645e-8f to 1, 6.1035156e-5f to 0x0400, 6.0975552e-5f to 0x03ff, 1e6f to 0x7c00,
        )
        for ((number, bits) in halves) assertEquals(bits, Layers.half(number), "$number")
        for (bits in halves.values - 0x7c00) assertEquals(bits, Layers.half(Layers.whole(bits).toFloat()))
    }

    /** How far the GPU's proposals get from the processor's, as a share of the step scale. */
    private suspend fun apart(gpu: Gpu, kind: NetworkKind = NetworkKind.of(PublishedWeights.load().width, gpu)): Double {
        val weights = PublishedWeights.load()
        val network = LearnedOptimizer(weights)
        val history = History(count, weights.initialScale)
        val scene = Scene(gpu)
        scene[SceneValue.CLOTH] = count
        scene[SceneValue.RUN] = GpuOptimizer.run(count)
        scene[SceneValue.LOG_REACH] = Double.POSITIVE_INFINITY
        scene.write()
        val passes = Passes(gpu, scene)
        val control = gpu.buffer("control", 32)
        val optimizer = GpuOptimizer(passes, weights, pinned, graph, control, kind)
        val random = Random(4)
        val expected = DoubleArray(3 * count)
        var worst = 0.0
        var squares = 0.0
        val together = DoubleArray(3)
        // Three proposals in a row, so that the memory the optimizer carries is checked too.
        repeat(3) { round ->
            val gradient = DoubleArray(3 * count) { (random.nextDouble() - 0.5) * if (it / 3 % 7 == 0) 5.0 else 0.01 }
            network.propose(gradient, history, pinned, graph, expected)
            gpu.write(optimizer.gradient, FloatArray(3 * count) { gradient[it].toFloat() })
            val encoder = gpu.encoder()
            optimizer.propose(encoder)
            encoder.submit()
            val update = gpu.floats(optimizer.update, 3 * count)
            val state = gpu.floats(optimizer.state, 3)
            val scale = exp(history.logScale.max())
            for (i in expected.indices) {
                val off = (update[i] - expected[i]) / scale
                worst = maxOf(worst, abs(off))
                together[i % 3] += off / (3 * count)
                squares += off * off
            }
            for (axis in 0 until 3) {
                assertTrue(
                    abs(state[axis] - history.logScale[axis]) < if (kind is Tiling && kind.bytes) {
                        6e-2
                    } else if (gpu.halves) {
                        2e-2
                    } else {
                        1e-4
                    },
                    "round $round: log scale ${state[axis]} for ${history.logScale[axis]}",
                )
            }
        }
        println(
            "${Arrangement.name(
                kind,
            )} in ${if (gpu.halves) 16 else 32}-bit floats the GPU's proposals differ from the processor's by at most $worst " +
                "of the step scale, and by ${sqrt(squares / (3 * expected.size))} in root mean square; " +
                "all vertices together by ${together.asList()}",
        )
        // What every vertex shares does not average out: it would carry the whole cloth away, step by step.
        val shared = if (kind is MatrixPrograms) {
            3e-4
        } else if (kind is Tiling && kind.bytes) {
            8e-3
        } else {
            2e-3
        }
        assertTrue(together.all { abs(it) < shared }, "the proposals push all of the cloth by ${together.asList()} of the step scale")
        optimizer.close()
        control.close()
        passes.close()
        scene.close()
        return worst
    }

    private companion object {
        /** How far one number of a proposal may get when the middle of the network is worked in bytes. */
        const val BYTES_APART = 0.2
    }
}
