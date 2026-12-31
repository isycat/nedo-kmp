package com.isycat.nedo.gpu

import com.isycat.nedo.sim.BodyPlanes
import com.isycat.nedo.sim.ClothEnergy
import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.sim.ClothSolver
import com.isycat.nedo.sim.ClothState
import com.isycat.nedo.sim.Collider
import com.isycat.nedo.sim.CollisionMesh
import com.isycat.nedo.sim.ContactDetector
import com.isycat.nedo.sim.ContactFilter
import com.isycat.nedo.sim.ContactPairs
import com.isycat.nedo.sim.ContactSnapshot
import com.isycat.nedo.sim.Intersections
import com.isycat.nedo.sim.LearnedOptimizer
import com.isycat.nedo.sim.NeuralOptimizer
import com.isycat.nedo.sim.Physics
import com.isycat.nedo.sim.SolverSettings
import com.isycat.nedo.sim.StepFrame
import com.isycat.nedo.sim.Stitches
import com.isycat.nedo.sim.Truncation
import com.isycat.nedo.weights.PublishedWeights
import kotlin.coroutines.resume
import kotlin.coroutines.suspendCoroutine
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class GpuContactTest {
    /** A sheet of [side] vertices a side, 1 cm apart, with a seam that joins two of its corners. */
    private val side = 14
    private val count = side * side
    private val rest = DoubleArray(3 * count) {
        when (it % 3) {
            0 -> 0.01 * (it / 3 % side)
            1 -> 1.0
            else -> 0.01 * (it / 3 / side)
        }
    }
    private val faces = IntArray(6 * (side - 1) * (side - 1)).also { faces ->
        var at = 0
        for (row in 0 until side - 1) {
            for (column in 0 until side - 1) {
                val v = row * side + column
                for (corner in intArrayOf(v, v + 1, v + side, v + 1, v + side + 1, v + side)) faces[at++] = corner
            }
        }
    }

    /** One stitch that joins two corners, and one that sews a corner onto the middle of an edge. */
    private val stitches =
        Stitches(intArrayOf(0, side - 1, side - 2, count - 1, count - side, count - side + 1), doubleArrayOf(0.0, 0.25), 50.0)
    private val model = ClothModel.ofRestMesh(rest, faces, stitches = stitches)

    /**
     * The sheet folded in half along its middle column, the upper half [gap] above the lower, with every coordinate
     * moved by up to half of [crumple].
     */
    private fun folded(gap: Double, random: Random, crumple: Double = 0.003): DoubleArray = DoubleArray(3 * count) {
        val column = it / 3 % side
        val over = column >= side / 2
        val crumple = crumple * (random.nextDouble() - 0.5)
        when (it % 3) {
            0 -> 0.01 * (if (over) side - 1 - column else column) + crumple
            1 -> 1.0 + (if (over) gap else 0.0) + crumple
            else -> 0.01 * (it / 3 / side) + crumple
        }
    }

    /** The pairs the processor lists within [radius], as numbers that name them: vertex and triangle pairs, then edges. */
    private fun onTheProcessor(mesh: CollisionMesh, x: DoubleArray, radius: Double, settings: SolverSettings): Pair<Set<Long>, Set<Long>> {
        val pairs = detected(mesh, x, radius, settings)
        val vertexPairs = (0 until pairs.vertexFaceCount).map { name(pairs.vertex[it], pairs.face[it], pairs.vertexFacePushes[it]) }
        val edgePairs = (0 until pairs.edgeEdgeCount).map { name(pairs.firstEdge[it], pairs.secondEdge[it], pairs.edgeEdgePushes[it]) }
        return vertexPairs.toSet() to edgePairs.toSet()
    }

    /** The pairs within [radius] at [x], as the solver on the processor lists them. */
    private fun detected(
        mesh: CollisionMesh,
        x: DoubleArray,
        radius: Double,
        settings: SolverSettings,
        pairs: ContactPairs = ContactPairs(),
    ): ContactPairs {
        val detector = ContactDetector(
            mesh,
            ContactFilter.of(model.topology, 1, model.stitches),
            settings.selfContact,
            ContactFilter.of(model.topology, settings.filterRings, model.stitches),
        )
        detector.detect(x, radius, pairs)
        return pairs
    }

    private fun name(first: Int, second: Int, pushes: Boolean): Long =
        (first.toLong() shl 32) or (second.toLong() shl 1) or (if (pushes) 1L else 0L)

    /** The pairs a list on the GPU holds, as the same numbers. No pair may be listed twice. */
    private fun listed(numbers: IntArray, kind: String): Set<Long> {
        val names = (0 until numbers.size / 2)
            .map { name(numbers[2 * it], numbers[2 * it + 1] and GpuSearch.PUSHES.inv(), numbers[2 * it + 1] and GpuSearch.PUSHES != 0) }
        val set = names.toSet()
        assertEquals(names.size, set.size, "the GPU listed a pair of $kind more than once")
        return set
    }

    private suspend fun searched(solver: GpuSolver): Searched = suspendCoroutine { waiting -> solver.searched { waiting.resume(it) } }

    /**
     * Checks that the GPU lists the pairs the processor lists. The GPU measures in 32-bit floats, so a pair whose
     * distance is within [EDGE] of the search distance may be listed by one and not by the other. The cloth, which goes to
     * [x] in this step, starts half as far from there as a list allows, and is looked for where it goes.
     */
    private suspend fun check(gpu: Gpu, settings: SolverSettings, collider: Collider?, x: DoubleArray) {
        val solver = GpuSolver(gpu, model, Physics(), settings, PublishedWeights.load(), x, collider)
        val mesh = solver.search.mesh
        val all = x + (collider?.current ?: DoubleArray(0))
        val placing = gpu.encoder()
        placing.copy(solver.positions, solver.candidate, solver.positions.bytes)
        placing.submit()
        val behind = settings.gamma * settings.queryRadius / 4
        gpu.write(solver.candidate, Points.pack(DoubleArray(x.size) { x[it] - if (it % 3 == 0) behind else 0.0 }))
        gpu.write(solver.inertial, Points.pack(x))
        val encoder = gpu.encoder()
        solver.search.demand(encoder)
        solver.search.searchIfAsked(encoder)
        encoder.submit()
        val found = searched(solver)
        assertEquals(null, found.failure)
        assertEquals(1, found.searches)
        val vertexPairs = listed(gpu.ints(solver.search.vertexPairs, 2 * found.vertexPairs), "a vertex and a triangle")
        val edgePairs = listed(gpu.ints(solver.search.edgePairs, 2 * found.edgePairs), "edges")
        val within = onTheProcessor(mesh, all, settings.queryRadius * (1 - EDGE), settings)
        val beyond = onTheProcessor(mesh, all, settings.queryRadius * (1 + EDGE), settings)
        println(
            "the GPU lists ${vertexPairs.size} pairs of a vertex and a triangle and ${edgePairs.size} pairs of edges; " +
                "the processor lists ${within.first.size} to ${beyond.first.size} and ${within.second.size} to ${beyond.second.size}",
        )
        assertTrue(within.first.size > count, "the scene has too few pairs of a vertex and a triangle to test anything")
        assertTrue(within.second.size > count, "the scene has too few pairs of edges to test anything")
        assertEquals(emptySet(), within.first - vertexPairs, "pairs of a vertex and a triangle the GPU missed")
        assertEquals(emptySet(), vertexPairs - beyond.first, "pairs of a vertex and a triangle only the GPU lists")
        assertEquals(emptySet(), within.second - edgePairs, "pairs of edges the GPU missed")
        assertEquals(emptySet(), edgePairs - beyond.second, "pairs of edges only the GPU lists")
        solver.close()
    }

    @Test
    fun theGpuListsThePairsTheProcessorLists(): GpuTestResult = gpuTest { gpu ->
        check(gpu, SolverSettings(), Sheets.box(), folded(0.004, Random(3)))
    }

    @Test
    fun aShortSearchDistanceListsTheSamePairsToo(): GpuTestResult = gpuTest { gpu ->
        // Cells are then narrower than the sheet is wide many times over, and the grid wraps around.
        check(gpu, SolverSettings(queryRadius = 0.006), Sheets.box(), folded(0.002, Random(5)))
    }

    @Test
    fun clothThatIgnoresItselfIsListedOnlyAgainstTheBody(): GpuTestResult = gpuTest { gpu ->
        check(gpu, SolverSettings(selfContact = false), Sheets.box(), folded(0.004, Random(9)))
    }

    @Test
    fun aSearchWithNoRoomForItsPairsSaysSoAndNothingMoves(): GpuTestResult = gpuTest { gpu ->
        // The sheet starts flat, which its lists are sized by, and is then shrunk to a fifth of its size: twenty-five
        // times the cloth within reach of every edge, where the lists have room for three layers.
        val shrunk = DoubleArray(3 * count) { if (it % 3 == 1) rest[it] else SHRUNK * rest[it] }
        val solver = GpuSolver(gpu, model, Physics(), SolverSettings(queryRadius = 0.006), PublishedWeights.load(), rest)
        gpu.write(solver.positions, Points.pack(shrunk))
        val encoder = gpu.encoder()
        solver.step(encoder)
        encoder.submit()
        val found = searched(solver)
        val failure = found.failure
        println(
            "with room for ${solver.search.pairRoom}, after ${found.searches} searches, ${found.vertexPairs} and ${found.edgePairs} pairs, a search with no room says: $failure",
        )
        assertTrue(failure != null && failure.contains("${found.edgePairs} pairs of edges"), "the search says: $failure")
        val after = suspendCoroutine { waiting -> solver.read { waiting.resume(it) } }
        val moved = after.indices.maxOf { abs(after[it] - shrunk[it]) }
        // Positions are kept as 32-bit remainders of a grid of 1/128 m, so they come back within a few nanometres.
        assertTrue(moved < 1e-8, "the cloth moved $moved m with its contacts unknown")
        solver.close()
    }

    @Test
    fun thePushBetweenPairsOnTheGpuIsTheirPushOnTheProcessor(): GpuTestResult = gpuTest { gpu ->
        val physics = Physics()
        val settings = SolverSettings()
        // The fold's two layers lie within reach of each other and of the box, and have slid a little during the step.
        val collider = Sheets.box(top = 0.9988)
        val random = Random(13)
        val x = folded(0.0015, random)
        val started = DoubleArray(3 * count) { x[it] + 2e-5 * (random.nextDouble() - 0.5) }
        val mesh = CollisionMesh.of(model.topology, collider.topology)
        val planes = BodyPlanes(count, collider.parts)
        collider.planes(x, planes, 0.01)
        val frame = StepFrame(started, started + collider.current, planes)
        val energy = ClothEnergy(model, physics, mesh)
        energy.pairContactStiffness = physics.bodyContactStiffness
        val without = DoubleArray(3 * mesh.vertexCount)
        energy.evaluate(x + collider.current, frame, without)
        frame.pairs = detected(mesh, x + collider.current, settings.queryRadius, settings)
        val expected = DoubleArray(3 * mesh.vertexCount)
        energy.evaluate(x + collider.current, frame, expected)

        val solver = GpuSolver(gpu, model, physics, settings, PublishedWeights.load(), started, collider)
        solver.pairContactStiffness = physics.bodyContactStiffness
        val placing = gpu.encoder()
        placing.copy(solver.positions, solver.candidate, solver.positions.bytes)
        placing.submit()
        gpu.write(solver.candidate, Points.pack(x))
        gpu.write(solver.inertial, Points.pack(started))
        val encoder = gpu.encoder()
        solver.search.demand(encoder)
        solver.search.searchIfAsked(encoder)
        solver.evaluate(encoder)
        encoder.submit()
        val gradient = gpu.floats(solver.optimizer.gradient, 3 * count)
        val scale = sqrt((0 until 3 * count).sumOf { expected[it] * expected[it] } / (3 * count))
        val fromPairs = sqrt((0 until 3 * count).sumOf { (expected[it] - without[it]) * (expected[it] - without[it]) } / (3 * count))
        val worst = (0 until 3 * count).maxOf { abs(gradient[it] - expected[it]) } / scale
        println(
            "with pairs pushing ${fromPairs / scale} of the gradient's root mean square, the GPU's gradient differs by at most $worst of it",
        )
        assertTrue(fromPairs > scale / 4, "the pairs push only ${fromPairs / scale} of the gradient: the scene tests too little")
        assertTrue(worst < 1e-3, "the gradients differ by $worst of their root mean square")
        solver.close()
    }

    @Test
    fun aMoveIsCutShortOnTheGpuAsOnTheProcessor(): GpuTestResult = gpuTest { gpu ->
        val settings = SolverSettings()
        // Two layers a millimetre and a half apart over a box, free of crossings. Every vertex is wanted up to 3 mm
        // away along each axis, which would take many through the other layer, and the box rises toward the cloth.
        val collider = Sheets.box(top = 0.9985)
        // Not every crumple will do: with 17 the closest point of a triangle lies so near one of its corners that two of
        // its sides are equally near in 32-bit floats. Each gives a plane that parts the pair, 4e-6 m of a move apart.
        val random = Random(18)
        val x = folded(0.0015, random, crumple = 0.0005) + collider.current
        val mesh = CollisionMesh.of(model.topology, collider.topology)
        val proposed = DoubleArray(x.size) {
            if (it < 3 * count) x[it] + 0.006 * (random.nextDouble() - 0.5) else x[it] + (if (it % 3 == 1) 0.001 else 0.0)
        }
        val snapshot = ContactSnapshot(mesh.vertexCount)
        x.copyInto(snapshot.reference)
        detected(mesh, x, settings.queryRadius, settings, snapshot.pairs)
        val expected = DoubleArray(x.size)
        Truncation(mesh, settings.queryRadius, settings.gamma).project(snapshot, x, proposed, expected)

        val solver = GpuSolver(gpu, model, Physics(), settings, PublishedWeights.load(), x.copyOf(3 * count), collider)
        val placing = gpu.encoder()
        placing.copy(solver.positions, solver.candidate, solver.positions.bytes)
        placing.submit()
        gpu.write(solver.inertial, Points.pack(x.copyOf(3 * count)))
        gpu.write(solver.wanted, Points.pack(proposed))
        val encoder = gpu.encoder()
        solver.search.demand(encoder)
        solver.search.searchIfAsked(encoder)
        solver.advance(encoder)
        encoder.submit()
        val moved = Points.unpack(gpu.ints(solver.candidate, Points.SIZE * mesh.vertexCount))
        val stopped = (0 until mesh.vertexCount).count { v -> (0 until 3).any { abs(expected[3 * v + it] - proposed[3 * v + it]) > 1e-7 } }
        val worst = moved.indices.maxOf { abs(moved[it] - expected[it]) }
        println("with $stopped of ${mesh.vertexCount} vertices cut short, the GPU's move is within $worst m of the processor's")
        assertTrue(stopped > count / 2, "only $stopped vertices are cut short: the scene tests too little")
        assertTrue(worst < CUT, "the moves are $worst m apart")
        solver.close()
    }

    @Test
    fun twoSheetsOnABoxMoveOnTheGpuAsOnTheProcessor(): GpuTestResult = gpuTest { gpu -> dropSheets(gpu, reuse = false) }

    @Test
    fun aListOfPairsThatIsKeptBetweenStepsServesAsLongAsTheProcessorsDoes(): GpuTestResult = gpuTest { gpu ->
        // Nothing is searched again before a vertex has gone as far as it may, so the pairs that matter are picked by how
        // far everything has drifted since.
        dropSheets(gpu, reuse = true)
    }

    @Test
    fun thePairsAMoveWasSiftedForAreAllThatTouchAfterIt(): GpuTestResult = gpuTest { gpu ->
        // Where the body is planes, nothing is sifted anew once a move is made. The forces have to be those of the pairs
        // sifted where the move has ended, while sheets settle on each other and slide.
        val physics = Physics()
        val settings = SolverSettings(bodyAsPlanes = true)
        val (start, faces, top) = Sheets.resting(physics)
        val sheets = ClothModel.ofRestMesh(start, faces)
        val solver = GpuSolver(gpu, sheets, physics, settings, PublishedWeights.load(), start, Sheets.box(top = top))
        val random = Random(20)
        solver.setVelocity(DoubleArray(start.size) { 0.4 * (random.nextDouble() - 0.5) })
        val both = 2 * start.size
        val log = gpu.buffer("forces", 4L * both * settings.iterations)
        var touching = 0
        for (step in 1..SETTLING) {
            val encoder = gpu.encoder()
            solver.step(encoder) { proposal ->
                val at = 4L * both * proposal
                encoder.copy(solver.optimizer.gradient, log, 4L * start.size, toOffset = at)
                solver.evaluate(encoder)
                encoder.copy(solver.optimizer.gradient, log, 4L * start.size, toOffset = at + 4L * start.size)
            }
            encoder.submit()
            val forces = gpu.floats(log, both * settings.iterations)
            for (proposal in 0 until settings.iterations) {
                val at = both * proposal
                val scale = maxOf(sqrt((0 until start.size).sumOf { (forces[at + it] * forces[at + it]).toDouble() } / start.size), LEAST)
                val apart = (0 until start.size).maxOf { abs(forces[at + it] - forces[at + start.size + it]) } / scale
                assertTrue(apart < SAME, "a force of proposal $proposal in step $step is $apart of the root mean square off")
            }
            val control = gpu.ints(solver.search.control, GpuSearch.CONTROL)
            touching = maxOf(touching, control[SIFTED_TO_TOUCH] + control[SIFTED_TO_TOUCH + 1])
        }
        println("up to $touching pairs were near enough to touch")
        assertTrue(touching > sheets.vertexCount, "only $touching pairs could touch: the scene tests too little")
        log.close()
        solver.close()
    }

    /**
     * Lets two sheets fall onto a box on the GPU, and checks every proposal of every step against the processor's answer
     * to the same question. While they fall, the whole steps are compared as well. See [Replay] for why no longer.
     */
    private suspend fun dropSheets(gpu: Gpu, reuse: Boolean) {
        // Everything at once: two sheets are let go a third of a millimetre out of reach of each other and of the box.
        // They fall onto the box and onto each other, and hang over its side: cloth pushes cloth, the box pushes
        // cloth, friction holds, and every move is cut short where it must be.
        val physics = Physics()
        val settings = SolverSettings(iterations = SOLVED, reuseContacts = reuse)
        val weights = PublishedWeights.load()
        // Every vertex starts up to 0.05 mm aside: in even sheets hundreds of pairs lie at the search distance to the last
        // bit, and which of them a run lists, and so how it goes on, is then left to rounding.
        val (even, faces) = Sheets.layers(0.0023)
        val random = Random(19)
        val start = DoubleArray(even.size) { even[it] + 1e-4 * (random.nextDouble() - 0.5) }
        val sheets = ClothModel.ofRestMesh(start, faces)
        val state = ClothState(start)
        val reference = ClothSolver(sheets, physics, settings, NeuralOptimizer(LearnedOptimizer(weights)), Sheets.box(top = 0.9977))
        reference.pairContactStiffness = physics.bodyContactStiffness
        val solver = GpuSolver(gpu, sheets, physics, settings, weights, start, Sheets.box(top = 0.9977))
        solver.pairContactStiffness = physics.bodyContactStiffness
        val crossings = Intersections(reference.mesh)
        val replay = Replay(gpu, solver, sheets, physics, settings, weights, Sheets.box(top = 0.9977))
        for (step in 1..STEPS) {
            replay.step()
            val all = suspendCoroutine { waiting -> solver.read { waiting.resume(it) } }
            val found = searched(solver)
            println(
                "step $step: ${found.searches} searches so far and ${found.vertexPairs + found.edgePairs} pairs; of ${replay.proposals} " +
                    "proposals the worst force is ${replay.force} of the root mean square off, the worst proposal ${replay.proposal} of " +
                    "its scale, the worst move ${replay.move} m, and ${replay.inexact} moves are more than ${Replay.EXACT} m off",
            )
            assertEquals(null, found.failure)
            assertEquals(0, crossings.count(all), "cloth passed through cloth or the box on the GPU")
            if (step <= FALLING) {
                reference.step(state)
                val apart = state.positions.indices.maxOf { abs(all[it] - state.positions[it]) }
                println("the sheets are $apart m apart")
                assertTrue(apart < CLOSE, "the sheets are $apart m apart")
            }
        }
        assertTrue(replay.force < FORCE, "a force is ${replay.force} of the root mean square off")
        val limit = if (gpu.halves) HALVES else FULL
        assertTrue(replay.proposal < limit, "a proposal is ${replay.proposal} of its scale off")
        assertTrue(replay.move < CLOSE, "a move is ${replay.move} m off")
        assertTrue(replay.inexact <= replay.proposals / 100, "${replay.inexact} of ${replay.proposals} moves are off")
        replay.close()
        solver.close()
    }

    private companion object {
        const val STEPS = 6
        const val SETTLING = 10

        /** How many pairs may touch, in the numbers the GPU keeps: see drift.wgsl. */
        const val SIFTED_TO_TOUCH = 89

        /** How far two sums of the same forces, added up in another order, may be apart, and the least force they are measured by, N. */
        const val SAME = 1e-3
        const val LEAST = 1e-4

        /**
         * Proposals a step for which two solvers can be compared. The usual 30 leave a step with new contacts so far
         * from solved that two runs on the processor that start a nanometre apart end a millimetre apart. At 120 they
         * end within 4e-6 m (measured on two sheets of 8 by 8 vertices over 10 steps).
         */
        const val SOLVED = 120

        /** The steps in which the sheets fall and have yet to press on anything. */
        const val FALLING = 3

        /** How near the two solvers must stay while the sheets fall, and how near any one move must be, m. */
        const val CLOSE = 2e-5

        /** How far off a force may be, as a share of the root mean square. Measured: 8e-4. */
        const val FORCE = 3e-3

        /**
         * How far off a proposal may be, as a share of its scale, where the network's weights are 16-bit floats, as in the
         * NeDO reference, and where they are 32-bit. Measured: 1.5e-2 to 7.1e-2 for the
         * worst of 720 proposals in a dozen runs, and 1.5e-5.
         */
        const val HALVES = 1e-1
        const val FULL = 1e-4

        /**
         * How far apart, m, a move cut short on the GPU and on the processor may end: a thousandth of its 5 mm way.
         * How cards round the last bit of a product differs, and between nearly parallel edges that bit turns the
         * plane. Measured: 4e-9 m on emulated Vulkan, 1.4e-6 on an RTX 4080 through CUDA, and at most 1.6e-6 in 60 runs
         * whose products were each a bit off by chance.
         */
        const val CUT = 5e-6

        const val SHRUNK = 0.2

        /** The share of the search distance within which 32-bit floats may put a pair on the other side of it. */
        const val EDGE = 1e-4
    }
}
