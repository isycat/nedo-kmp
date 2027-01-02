package com.isycat.nedo.gpu

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertTrue

class GpuTest {
    @Test
    fun aProgramDoublesNumbersOnTheGpuAndTheyAreReadBack(): GpuTestResult = gpuTest { gpu ->
        println("computing on ${gpu.name}")
        val numbers = FloatArray(1000) { it * 0.5f }
        val source = gpu.buffer("source", 4L * numbers.size)
        val target = gpu.buffer("target", 4L * numbers.size)
        gpu.write(source, numbers)
        val program = gpu.program("doubling", Shaders.DOUBLING, "double", listOf(Slot.READ, Slot.WRITE))
        val bindings = gpu.bindings(program, listOf(source, target))
        val encoder = gpu.encoder()
        encoder.run(program, bindings, groups(numbers.size))
        encoder.submit()
        assertContentEquals(FloatArray(numbers.size) { it * 1f }, gpu.floats(target, numbers.size))
        assertContentEquals(intArrayOf(2f.toRawBits()), gpu.ints(target, 1, offset = 8))
        bindings.close()
        source.close()
        target.close()
    }

    /** A GPU takes 65,535 workgroups along one axis, so a long pass goes on in a second row of them. */
    @Test
    fun aPassOverMoreThanOneRowOfWorkgroupsReachesEveryItemOnce(): GpuTestResult = gpuTest { gpu ->
        val items = WORKGROUP * (Passes.ROW + 1)
        val counts = gpu.buffer("counts", 4L * items)
        gpu.write(counts, IntArray(items))
        val program = gpu.program("counting", Shaders.MATH + COUNTING, "count", listOf(Slot.WRITE))
        val bindings = gpu.bindings(program, listOf(counts))
        val encoder = gpu.encoder()
        encoder.run(program, bindings, Passes.ROW, 2)
        encoder.submit()
        assertTrue(gpu.ints(counts, items).all { it == 1 })
        bindings.close()
        counts.close()
    }

    /** More kinds of work than are kept to be handed over again, each of them over and over, while what came before may still run. */
    @Test
    fun workThatComesAgainReadsWhatWasWrittenSince(): GpuTestResult = gpuTest { gpu ->
        val source = gpu.buffer("source", 4L * WORKGROUP)
        val program = gpu.program("doubling", Shaders.DOUBLING, "double", listOf(Slot.READ, Slot.WRITE))
        val targets = List(10) { gpu.buffer("target", 4L * WORKGROUP) }
        val bound = targets.map { gpu.bindings(program, listOf(source, it)) }
        repeat(4) { round ->
            // Work with memory that is gone right after is none that comes again.
            val passing = gpu.buffer("passing", 4L * WORKGROUP)
            val once = gpu.bindings(program, listOf(source, passing))
            for ((kind, bindings) in (bound + bound.take(3) + once).withIndex()) {
                gpu.write(source, FloatArray(WORKGROUP) { 100f * round + kind })
                val encoder = gpu.encoder()
                encoder.run(program, bindings, 1)
                encoder.submit()
            }
            once.close()
            passing.close()
            for ((kind, target) in targets.withIndex()) {
                val last = if (kind < 3) bound.size + kind else kind
                assertContentEquals(FloatArray(WORKGROUP) { 2 * (100f * round + last) }, gpu.floats(target, WORKGROUP))
            }
        }
        (bound + targets + source).forEach { it.close() }
    }

    private companion object {
        val COUNTING = """
            @group(0) @binding(0) var<storage, read_write> counts: array<atomic<u32>>;

            @compute @workgroup_size(64)
            fn count(@builtin(global_invocation_id) id: vec3<u32>) {
                let item = numbered(id);
                if (item < arrayLength(&counts)) {
                    atomicAdd(&counts[item], 1u);
                }
            }
        """.trimIndent()
    }
}
