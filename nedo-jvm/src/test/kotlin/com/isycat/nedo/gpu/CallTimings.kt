package com.isycat.nedo.gpu

import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.sim.Physics
import com.isycat.nedo.sim.SolverSettings
import com.isycat.nedo.weights.PublishedWeights
import java.lang.foreign.ValueLayout.JAVA_FLOAT
import kotlin.coroutines.resume
import kotlin.coroutines.suspendCoroutine
import kotlin.test.Test

/**
 * Says what the way from the JVM to the library and back costs, when the environment has `NEDO_TIMINGS`: a call, recording a
 * time step, and the trip to the GPU for the vertices, copied into an array and left where they are.
 */
class CallTimings {
    @Test
    fun callsAndTripsAreTimed() {
        if (System.getenv("NEDO_TIMINGS") == null) return
        gpuTest { gpu ->
            println("timing on ${gpu.name}")
            time("a poll with nothing to tell", 200_000) { gpu.poll() }
            for (side in listOf(32, 100)) {
                val rest = DoubleArray(3 * side * side) {
                    if (it % 3 ==
                        1
                    ) {
                        0.0
                    } else {
                        0.01 * if (it % 3 == 0) it / 3 % side else it / 3 / side
                    }
                }
                val faces = (0 until (side - 1) * (side - 1)).flatMap {
                    val a = it / (side - 1) * side + it % (side - 1)
                    listOf(a, a + side, a + 1, a + 1, a + side, a + side + 1)
                }.toIntArray()
                val solver =
                    GpuSolver(
                        gpu,
                        ClothModel.ofRestMesh(rest, faces),
                        Physics(),
                        SolverSettings(iterations = 5),
                        PublishedWeights.load(),
                        rest,
                    )
                val count = side * side
                val view = GpuView(gpu, solver, Skin(IntArray(count) { it }, FloatArray(2 * count), IntArray(count)))
                println("$count vertices")
                val encoder = gpu.encoder()
                solver.step(encoder)
                encoder.submit()
                gpu.poll(wait = true)
                time("read, into a DoubleArray", 200) { suspendCoroutine { waiting -> solver.read { waiting.resume(Unit) } } }
                time("show, left off the heap", 200) { suspendCoroutine { waiting -> view.show { waiting.resume(Unit) } } }
                var sum = 0f
                time("every shown position read from the segment", 200) {
                    val segment = view.vertices.segment
                    for (v in 0 until count) {
                        for (axis in 0 until 3) sum += segment.get(JAVA_FLOAT, v.toLong() * GpuView.VERTEX_BYTES + 4 * axis)
                    }
                }
                println("  ($sum)")
                view.close()
                solver.close()
            }
        }
    }

    /** Prints the middle of [times] runs of [work], after as many to warm up. */
    private suspend inline fun time(what: String, times: Int, work: () -> Unit) {
        repeat(times) { work() }
        val took = LongArray(times) {
            val start = System.nanoTime()
            work()
            System.nanoTime() - start
        }
        took.sort()
        println("  $what: ${took[times / 2] / 1000.0} µs (${took[times / 10] / 1000.0} to ${took[times * 9 / 10] / 1000.0})")
    }
}
