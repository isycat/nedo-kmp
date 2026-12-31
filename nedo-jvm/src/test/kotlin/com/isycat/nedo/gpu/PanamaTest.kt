package com.isycat.nedo.gpu

import com.isycat.nedo.sim.ClothMaterial
import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.sim.Collider
import com.isycat.nedo.sim.Physics
import com.isycat.nedo.sim.SolverSettings
import com.isycat.nedo.sim.Stage
import com.isycat.nedo.weights.PublishedWeights
import java.lang.foreign.ValueLayout.JAVA_FLOAT
import kotlin.coroutines.resume
import kotlin.coroutines.suspendCoroutine
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** What only the way through Java's foreign function interface can get wrong. */
class PanamaTest {
    private val weights = PublishedWeights.load()

    /** A sheet of [SIDE] by [SIDE] vertices 2 cm apart, half a metre up. */
    private val rest = DoubleArray(3 * SIDE * SIDE) {
        when (it % 3) {
            0 -> 0.02 * (it / 3 % SIDE)
            1 -> 0.5
            else -> 0.02 * (it / 3 / SIDE)
        }
    }
    private val faces = (0 until (SIDE - 1) * (SIDE - 1)).flatMap {
        val a = it / (SIDE - 1) * SIDE + it % (SIDE - 1)
        listOf(a, a + SIDE, a + 1, a + 1, a + SIDE, a + SIDE + 1)
    }.toIntArray()
    private val model = ClothModel.ofRestMesh(rest, faces, ClothMaterial(), BooleanArray(SIDE * SIDE) { it == 0 })
    private val skin = Skin(IntArray(SIDE * SIDE) { it }, FloatArray(2 * SIDE * SIDE), IntArray(SIDE * SIDE))

    private fun solver(gpu: Gpu, collider: Collider? = null) =
        GpuSolver(gpu, model, Physics(), SolverSettings(iterations = 3), weights, rest, collider)

    private fun Gpu.record(work: (GpuEncoder) -> Unit) {
        val encoder = encoder()
        work(encoder)
        encoder.submit()
    }

    private suspend fun GpuSolver.positions(): DoubleArray = suspendCoroutine { waiting -> read { waiting.resume(it) } }

    @Test
    fun whatTheLibraryRefusesIsThrownHere() = gpuTest { gpu ->
        val refused = assertFailsWith<IllegalArgumentException> { GpuSimulator(gpu, weights, stepsALook = 0) }
        assertContains(refused.message.orEmpty(), "not 0")
        assertFailsWith<IllegalArgumentException> { GpuSolver(gpu, model, Physics(), SolverSettings(), weights, DoubleArray(3)) }
        solver(gpu).use { solver ->
            GpuView(gpu, solver, skin).use { view -> assertFailsWith<IllegalArgumentException> { view.show(back = 2.0) { } } }
        }
        // And it goes on working after that.
        solver(gpu).use { solver ->
            gpu.record { solver.step(it) }
            assertTrue(solver.positions()[3 * SIDE * SIDE - 2] < 0.5)
        }
    }

    @Test
    fun aSolverDoesAllThatItsInterfaceSays() = gpuTest { gpu ->
        // A tetrahedron far to the side, whose place is told with the cloth's.
        val body =
            Collider(
                doubleArrayOf(3.0, 0.0, 0.0, 4.0, 0.0, 0.0, 3.0, 1.0, 0.0, 3.0, 0.0, 1.0),
                intArrayOf(0, 2, 1, 0, 1, 3, 1, 2, 3, 0, 3, 2),
            )
        val solver = solver(gpu, body)
        solver.setVelocity(DoubleArray(rest.size) { if (it % 3 == 0) 0.3 else 0.0 })
        val moved = DoubleArray(12) { body.current[it] + 0.002 }
        body.moveTo(moved)
        solver.moveCollider()
        solver.pairContactStiffness = 10.0
        solver.pin(DoubleArray(rest.size) { rest[it] + 0.001 })
        solver.set(Physics(gravity = 0.0))
        gpu.record {
            solver.step(it)
            solver.rest(it)
        }
        val after = solver.positions()
        assertEquals(rest.size + 12, after.size)
        val body0 = rest.size
        assertTrue((0 until 12).all { abs(after[body0 + it] - moved[it]) < 1e-6 }, "the collider is not where it was moved to")
        assertTrue(abs(after[0] - rest[0] - 0.001) < 1e-6, "the pin was not moved: ${after[0]}")
        // Without gravity the far corner goes on as it was thrown, and does not fall.
        val far = rest.size - 3
        assertTrue(
            abs(after[far] - rest[far] - 0.001) < 2e-4 && abs(after[far + 1] - rest[far + 1]) < 1e-4,
            "${after[far]}, ${after[far + 1]}",
        )
        suspendCoroutine { waiting ->
            solver.readRest { forces, velocity ->
                assertEquals(rest.size, forces.size)
                assertTrue(abs(velocity[far] - 0.3) < 0.06, "the far corner goes at ${velocity[far]} m/s")
                waiting.resume(Unit)
            }
        }
        val found = suspendCoroutine { waiting -> solver.searched { waiting.resume(it) } }
        assertNull(found.failure)
        assertEquals(1, found.steps)
        assertTrue(found.searches >= 1)
        solver.close()
    }

    /** An application that draws polls once a frame, and never waits. */
    @Test
    fun aSimulationGoesOnFromPollToPoll() = gpuTest { gpu ->
        var steps = 0
        GpuSimulator(gpu, weights).start(Stage(model, Physics(), SolverSettings(iterations = 3), rest)).use { simulation ->
            repeat(3) {
                val standing = simulation.advance()
                assertTrue(standing.steps > steps)
                steps = standing.steps
                assertEquals(rest.size, standing.velocity.size)
            }
        }
        assertEquals(12, steps)
    }

    @Test
    fun aRendererReadsTheVerticesWhereTheLibraryWritesThem() = gpuTest { gpu ->
        val solver = solver(gpu)
        val view = GpuView(gpu, solver, skin)
        val place = view.vertices.address
        gpu.record { solver.step(it) }
        suspendCoroutine { waiting -> view.show { waiting.resume(Unit) } }
        val solved = solver.positions()
        val at = (SIDE * SIDE - 1L) * GpuView.VERTEX_BYTES + 4
        assertEquals(solved[rest.size - 2].toFloat(), view.vertices.segment.get(JAVA_FLOAT, at), 1e-6f)
        assertEquals(place, view.vertices.address)
        // Closed while the vertices are on their way: they arrive nowhere, and reading them throws and does no harm.
        val segment = view.vertices.segment
        var told = false
        view.show { told = true }
        view.close()
        assertFailsWith<IllegalStateException> { segment.get(JAVA_FLOAT, 0) }
        gpu.poll(wait = true)
        assertTrue(told)
        assertFailsWith<IllegalStateException> { view.show { } }
        solver.close()
    }

    @Test
    fun closingTheGpuClosesWhatIsOnIt() {
        var opened: Gpu? = null
        openGpu(onError = { error(it) }) { opened = it }
        val gpu = assertNotNull(opened)
        val solver = solver(gpu)
        val view = GpuView(gpu, solver, skin)
        gpu.record { solver.step(it) }
        var read = false
        solver.read { read = true }
        val given = gpu.encoder()
        gpu.close()
        gpu.close()
        assertTrue(read, "what was asked for before is still told")
        assertFailsWith<IllegalStateException> { view.vertices.segment.get(JAVA_FLOAT, 0) }
        assertFailsWith<IllegalStateException> { solver.step(given) }
        assertFailsWith<IllegalStateException> { gpu.poll() }
        solver.close()
        view.close()
    }

    @Test
    fun memoryOfItsOwnTakesRecords() {
        SharedMemory(48).use { memory ->
            memory.scatter(intArrayOf(1, 2, 3, 4), 2, 16, 4)
            assertEquals(listOf(1, 2, 3, 4), memory.gather(2, 2, 16, 4).toList())
            assertEquals(0, memory.gather(1, 1, 4).single())
            assertFailsWith<IllegalArgumentException> { memory.gather(1, 2, 4) }
            assertFailsWith<IndexOutOfBoundsException> { memory.gather(4, 1, 16) }
        }
    }

    private companion object {
        const val SIDE = 9
    }
}
