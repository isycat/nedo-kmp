package com.isycat.nedo.gpu

import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.sim.Physics
import com.isycat.nedo.sim.SolverSettings
import com.isycat.nedo.weights.PublishedWeights
import kotlin.coroutines.resume
import kotlin.coroutines.suspendCoroutine
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** Cloth that piles up past the room its lists were given costs memory, and not the simulation. */
class GpuRoomTest {
    private val holding = Physics(frictionHolds = true)
    private val settings = SolverSettings(iterations = SOLVED, queryRadius = SEARCHED)
    private val weights = PublishedWeights.load()
    private val start: DoubleArray
    private val model: ClothModel
    private val top: Double

    init {
        val scene = Sheets.resting(holding)
        start = scene.first
        model = ClothModel.ofRestMesh(start, scene.second)
        top = scene.third
    }

    /** The sheets spread a hundred times as wide, where nothing is within reach of anything. */
    private val spread = DoubleArray(start.size) { if (it % 3 == 1) start[it] else SPREAD * start[it] }

    /**
     * A solver whose lists are sized by the cloth as [sizedBy] has it. The cloth is then put where [start] has it,
     * every vertex sliding along x at half the speed below which friction fades.
     */
    private fun solver(gpu: Gpu, sizedBy: DoubleArray): GpuSolver {
        val box = Sheets.box(top)
        val solver = GpuSolver(gpu, model, holding, settings, weights, sizedBy, box)
        solver.pairContactStiffness = holding.bodyContactStiffness
        gpu.write(solver.positions, Points.pack(start + box.current))
        solver.setVelocity(DoubleArray(start.size) { if (it % 3 == 0) 0.5 * holding.frictionSpeed else 0.0 })
        return solver
    }

    private suspend fun look(gpu: Gpu, solver: GpuSolver, steps: Int): Searched {
        val encoder = gpu.encoder()
        repeat(steps) { solver.step(encoder) }
        encoder.submit()
        return suspendCoroutine { waiting -> solver.searched { waiting.resume(it) } }
    }

    private suspend fun cloth(solver: GpuSolver): DoubleArray = suspendCoroutine { waiting -> solver.read { waiting.resume(it) } }

    @Test
    fun listsWithNoRoomGrowAndTheStepsAreTakenAsIfThereHadBeenRoom(): GpuTestResult = gpuTest { gpu ->
        val roomy = solver(gpu, start)
        val wanted = look(gpu, roomy, STEPS)
        assertEquals(null, wanted.failure, "the lists sized by the cloth as it lies have no room for it")
        val tight = solver(gpu, spread)
        val room = tight.search.pairRoom
        var found = look(gpu, tight, STEPS)
        assertTrue(found.failure != null, "the lists sized by the spread cloth have room for it as it lies: the scene tests nothing")
        assertEquals(0, found.steps, "steps were counted though the cloth could not move")
        var grown = 0
        while (found.failure != null) {
            assertEquals(null, tight.makeRoom(found, STEPS - found.steps))
            grown++
            found = look(gpu, tight, STEPS - found.steps)
        }
        val expected = cloth(roomy)
        val got = cloth(tight)
        val apart = got.indices.maxOf { abs(got[it] - expected[it]) }
        println(
            "lists with room for $room pairs grew $grown times to ${tight.search.pairRoom} for ${found.vertexPairs} and " +
                "${found.edgePairs} pairs; after $STEPS steps the cloth is within $apart m of the cloth that had room from the start",
        )
        assertEquals(STEPS, found.steps)
        // Two runs on a GPU differ in their last bits, so a pair that lies at the search distance to within those bits
        // is listed by one and not by the other: seen once in fourteen runs.
        val pairs = wanted.vertexPairs + wanted.edgePairs
        val differing = abs(wanted.vertexPairs - found.vertexPairs) + abs(wanted.edgePairs - found.edgePairs)
        assertTrue(
            differing * PAIRS_PER_DIFFERENCE <= pairs,
            "${found.vertexPairs} and ${found.edgePairs} pairs for ${wanted.vertexPairs} and ${wanted.edgePairs}",
        )
        assertEquals(wanted.holding, found.holding)
        assertTrue(apart < CLOSE, "the cloth is $apart m from where it would be had there been room")
        roomy.close()
        tight.close()
    }

    @Test
    fun aTableOfWhatFrictionHoldsWithNoRoomGrowsAndLosesNothing(): GpuTestResult = gpuTest { gpu ->
        val roomy = solver(gpu, start)
        val tight = solver(gpu, start)
        tight.pairs.resize(PLACES, again = false)
        var grown = 0
        var lost = 0
        repeat(STEPS) {
            look(gpu, roomy, 1)
            val found = look(gpu, tight, 1)
            lost += found.forgotten
            val before = tight.pairs.places
            assertEquals(null, tight.makeRoom(found, 0))
            if (tight.pairs.places > before) grown++
        }
        val wanted = look(gpu, roomy, 0)
        val found = look(gpu, tight, 0)
        val expected = cloth(roomy)
        val got = cloth(tight)
        val apart = got.indices.maxOf { abs(got[it] - expected[it]) }
        println(
            "a table of $PLACES places grew $grown times to ${tight.pairs.places} and holds ${found.holding} pairs, after " +
                "$lost had found no room in it; after $STEPS steps the cloth is within $apart m of the cloth whose table had room from the start",
        )
        assertTrue(lost > 0, "no pair found the table full: the scene tests nothing")
        assertTrue(wanted.holding > PLACES, "the pairs held would have fitted the small table")
        assertEquals(wanted.holding, found.holding)
        assertEquals(0, found.forgotten)
        assertTrue(apart < CLOSE, "the cloth is $apart m from where it would be had there been room")
        roomy.close()
        tight.close()
    }

    @Test
    fun stepsHandedOverAheadGiveTheSameClothAlsoWhenTheyMeetListsWithNoRoom(): GpuTestResult = gpuTest { gpu ->
        val roomy = solver(gpu, start)
        val simulation = GpuSimulation(gpu, model.vertexCount, stepsALook = 2) {
            solver(gpu, spread).also { it.pairs.resize(CROWDED, again = false) }
        }
        repeat(2) {
            val encoder = gpu.encoder()
            repeat(2) { roomy.step(encoder) }
            roomy.rest(encoder)
            encoder.submit()
            val expected = cloth(roomy)
            val got = simulation.advance()
            val apart = got.positions.indices.maxOf { abs(got.positions[it] - expected[it]) }
            println("after ${got.steps} steps, handed over ahead, the cloth is within $apart m of the cloth that had room from the start")
            assertEquals(2 * (it + 1), got.steps)
            assertTrue(apart < CLOSE, "the cloth is $apart m from where it would be had each step been waited for")
        }
        roomy.close()
        simulation.close()
    }

    private companion object {
        const val SPREAD = 100.0
        const val STEPS = 3

        /**
         * How far the search looks, m: not twice the 10 mm between the sheets' vertices, as the usual distance is, where
         * whole rows of pairs lie just at the search distance and the last bit says which are listed.
         */
        const val SEARCHED = 0.0193

        /** Proposals a step, at which the solve no longer amplifies the last bits. See GpuHoldsTest. */
        const val SOLVED = 120

        /** As far as 32-bit forces added in any order leave two runs of the same steps apart, m. See GpuHoldsTest. */
        const val CLOSE = 2e-5

        /** Of this many pairs, one may be in one run's lists and not the other's: seen was 3 of 8,967. */
        const val PAIRS_PER_DIFFERENCE = 1000

        /** Places in a table that is too small for the pairs the sheets hold. */
        const val PLACES = 16

        /** Places in a table that has room for those pairs, but is then more than half full. */
        const val CROWDED = 512
    }
}
