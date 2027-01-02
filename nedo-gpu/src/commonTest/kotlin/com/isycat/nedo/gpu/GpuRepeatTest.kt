package com.isycat.nedo.gpu

import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.sim.Physics
import com.isycat.nedo.sim.SolverSettings
import com.isycat.nedo.weights.PublishedWeights
import kotlin.coroutines.resume
import kotlin.coroutines.suspendCoroutine
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** With [SolverSettings.exactRepeats] the same run ends the same to the last bit. */
class GpuRepeatTest {
    @Test
    fun clothOnABodyOfPlanesRepeatsExactly(): GpuTestResult = gpuTest { gpu ->
        repeats(gpu, SolverSettings(iterations = 5, queryRadius = 0.008, filterRings = 1, bodyAsPlanes = true, reuseContacts = true))
    }

    @Test
    fun clothOnABodyItMayNotCrossRepeatsExactly(): GpuTestResult = gpuTest { gpu ->
        repeats(gpu, SolverSettings(iterations = 5, queryRadius = 0.008, filterRings = 1))
    }

    @Test
    fun proposalsOnACoarserClothRepeatExactly(): GpuTestResult = gpuTest { gpu ->
        repeats(gpu, SolverSettings(iterations = 4, queryRadius = 0.008, filterRings = 1, coarse = 2))
    }

    @Test
    fun clothRepeatsExactlyWhereAProgramCanUseFewBuffers(): GpuTestResult = gpuTest { gpu ->
        val few = object : Gpu by gpu {
            override val buffersAtOnce: Int = 8
        }
        repeats(few, SolverSettings(iterations = 5, queryRadius = 0.008, filterRings = 1, bodyAsPlanes = true, reuseContacts = true))
    }

    /** A list may run out of room in the middle of a step, when the optimizer has already moved on what it remembers. */
    @Test
    fun aStepTakenAgainEndsAsIfItHadHadRoom(): GpuTestResult = gpuTest { gpu ->
        takenAgain(gpu, SolverSettings(iterations = 5, bodyAsPlanes = true))
    }

    @Test
    fun aStepTakenAgainOnACoarserClothEndsAsIfItHadHadRoom(): GpuTestResult = gpuTest { gpu ->
        takenAgain(gpu, SolverSettings(iterations = 4, coarse = 2))
    }

    private suspend fun takenAgain(gpu: Gpu, proposals: SolverSettings) {
        // Every step searches. A list that is kept would be searched anew only for the step that is taken again.
        val settings = proposals.copy(
            queryRadius = 0.008,
            filterRings = 1,
            exactRepeats = true,
            reuseContacts = false,
        )
        val whole = fall(gpu, settings)
        val again = fall(gpu, settings, stopped = 3)
        for (step in whole.indices) {
            val other = whole[step].indices.count { whole[step][it] != again[step][it] }
            assertEquals(0, other, "numbers that differ after step ${step + 1}")
        }
    }

    /** Lets two sheets, thrown about, fall onto a box twice, and compares every bit of where they are after every step. */
    private suspend fun repeats(gpu: Gpu, settings: SolverSettings) {
        val exact = settings.copy(exactRepeats = true)
        val first = fall(gpu, exact)
        val second = fall(gpu, exact)
        for (step in first.indices) {
            val other = first[step].indices.count { first[step][it] != second[step][it] }
            assertEquals(0, other, "numbers that differ after step ${step + 1}")
        }
        val usual = List(2) { fall(gpu, settings) }
        val parted = usual[0].indices.firstOrNull { !usual[0][it].contentEquals(usual[1][it]) }
        println("without exact repeats, two runs " + if (parted == null) "end the same here too" else "part in step ${parted + 1}")
    }

    /** The bits of where the sheets are after each step. The one numbered [stopped] is told in its midst that a list has no room, and taken again. */
    private suspend fun fall(gpu: Gpu, settings: SolverSettings, stopped: Int? = null): List<IntArray> {
        val (start, faces) = Sheets.layers(0.0019, SIDE)
        val random = Random(7)
        val model = ClothModel.ofRestMesh(start, faces)
        val solver = GpuSolver(gpu, model, Physics(), settings, PublishedWeights.load(), start, Sheets.box(top = 0.9985))
        solver.setVelocity(DoubleArray(start.size) { 0.1 * (random.nextDouble() - 0.5) - if (it % 3 == 1) 0.2 else 0.0 })
        val full = gpu.buffer("full", Int.SIZE_BYTES.toLong())
        gpu.write(full, intArrayOf(1))
        val steps = List(STEPS) { step ->
            if (step == stopped) {
                val encoder = gpu.encoder()
                solver.step(encoder) { proposal ->
                    if (proposal == 2) encoder.copy(full, solver.search.control, full.bytes, toOffset = full.bytes * GpuSearch.CONTROL_FULL)
                }
                encoder.submit()
                val found = suspendCoroutine { waiting -> solver.searched { waiting.resume(it) } }
                assertTrue(found.failure != null && found.steps == step, "the step was not stopped")
                assertEquals(null, solver.makeRoom(found, 1))
            }
            val encoder = gpu.encoder()
            solver.step(encoder)
            encoder.submit()
            gpu.ints(solver.positions, Points.SIZE * model.vertexCount)
        }
        val control = gpu.ints(solver.search.control, GpuSearch.CONTROL)
        val near = maxOf(control[SIFTED] + control[SIFTED + 1], control[SIFTED_FOR_A_MOVE] + control[SIFTED_FOR_A_MOVE + 1])
        // How many differs from run to run without exact repeats.
        assertTrue(near > LEAST_NEAR || !settings.exactRepeats, "only $near pairs are near enough to touch: the scene tests too little")
        full.close()
        solver.close()
        return steps
    }

    /** Pushes on one vertex are added up in whole numbers, which must have room for however many push the same way. */
    @Test
    fun aThousandOfTheHardestPushesAddUp(): GpuTestResult = gpuTest { gpu ->
        val scene = Scene(gpu)
        scene[SceneValue.CLOTH] = 1
        scene[SceneValue.CLOTH_STIFFNESS] = 1000.0
        scene[SceneValue.CLOTH_RADIUS] = 0.002
        scene.write()
        val make = Passes(gpu, scene)
        val pushed = gpu.buffer("pushes", GpuPairs.PUSH)
        val gradient = gpu.buffer("gradient", 12L)
        gpu.write(pushed, IntArray(6))
        gpu.write(gradient, FloatArray(3))
        val steps = Shaders.STEP_OF_PUSH
        val encoder = gpu.encoder()
        make.pass(steps + Shaders.SUM_IN_STEPS + PUSHING, "push_hard", PUSHES, "w", pushed).run(encoder)
        make.pass(steps + Shaders.TAKE_PUSHES + Shaders.SETTLE, "settle", 1, "ww", pushed, gradient).run(encoder)
        encoder.submit()
        val sums = gpu.floats(gradient, 3)
        // The hardest push is 2 N.
        assertEquals(2f * PUSHES, sums[0], 0.01f)
        assertEquals(-1.9f * PUSHES, sums[1], 0.01f)
        assertEquals(0.001f * PUSHES, sums[2], 1e-5f)
        assertTrue(gpu.ints(pushed, 6).all { it == 0 }, "the sums are not zero for the next time")
        make.close()
        scene.close()
        pushed.close()
        gradient.close()
    }

    private companion object {
        const val SIDE = 24
        const val STEPS = 8
        const val PUSHES = 1024
        const val LEAST_NEAR = 100

        /** Where the GPU counts the pairs of a vertex and a triangle, and then of edges, that were near in the last move. See drift.wgsl. */
        const val SIFTED_FOR_A_MOVE = 105

        /** The same for those that touch. */
        const val SIFTED = 89

        val PUSHING = """
            @group(0) @binding(1) var<storage, read_write> gradient: array<Sum>;

            @compute @workgroup_size(64)
            fn push_hard(@builtin(global_invocation_id) id: vec3<u32>) {
                add(0u, 2.0);
                add(1u, -1.9);
                add(2u, 0.001);
            }
        """.trimIndent()
    }
}
