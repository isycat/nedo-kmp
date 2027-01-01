package com.isycat.nedo.gpu

import com.isycat.nedo.sim.BodyPlanes
import com.isycat.nedo.sim.ClothEnergy
import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.sim.ClothSolver
import com.isycat.nedo.sim.ClothState
import com.isycat.nedo.sim.Collider
import com.isycat.nedo.sim.CollisionMesh
import com.isycat.nedo.sim.LearnedOptimizer
import com.isycat.nedo.sim.NeuralOptimizer
import com.isycat.nedo.sim.Physics
import com.isycat.nedo.sim.SolverSettings
import com.isycat.nedo.sim.Stays
import com.isycat.nedo.sim.StepFrame
import com.isycat.nedo.sim.Stitches
import com.isycat.nedo.weights.PublishedWeights
import kotlin.coroutines.resume
import kotlin.coroutines.suspendCoroutine
import kotlin.math.abs
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertTrue

class GpuSolverTest {
    /** A square sheet of [side] vertices a side, 1 cm apart, hung by two corners, with one stitch across it. */
    private val side = 12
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
    private val pinned = BooleanArray(count) { it == 0 || it == side - 1 }
    private val stitches = Stitches(intArrayOf(count - 1, count - side, count - side + 1), doubleArrayOf(0.25), 50.0, limit = 2e-4)

    // The sheet is stayed in two groups along a slanting line: one has gone less than its reach, the other more.
    // Each group is pulled [hard] times its limit, and a vertex's share of its group goes by [share].
    private fun stays(hard: Double, share: (Int) -> Double): Stays {
        val whole = DoubleArray(2)
        for (v in 0 until count) whole[v % 2] += share(v)
        return Stays(
            DoubleArray(3 * count) { doubleArrayOf(0.6, 0.8, 0.0)[it % 3] },
            DoubleArray(count) { 0.6 * rest[3 * it] + 0.8 * rest[3 * it + 1] - if (it % 2 == 0) 0.02 else 0.1 },
            DoubleArray(count) { share(it) / whole[it % 2] },
            IntArray(count) { it % 2 },
            limit = doubleArrayOf(hard * 0.02, hard * 0.03),
            reach = doubleArrayOf(0.05, 0.04),
        )
    }

    // For the gradient, stays that pull as hard as the cloth does, and unevenly. For a held sheet, stays that pull
    // about as hard as its weight, evenly.
    private val crumpled = ClothModel.ofRestMesh(rest, faces, pinned = pinned, stitches = stitches, stays = stays(100.0) { 1.0 + it % 3 })
    private val model = ClothModel.ofRestMesh(rest, faces, pinned = pinned, stitches = stitches)
    private val stayed = ClothModel.ofRestMesh(rest, faces, pinned = pinned, stitches = stitches, stays = stays(1.0) { 1.0 })

    @Test
    fun theGradientOnTheGpuIsTheGradientOnTheProcessor(): GpuTestResult = gpuTest { gpu ->
        val physics = Physics()
        val random = Random(7)
        // A crumpled sheet, so that the membrane, bending, the stitch and the stays all pull.
        val x = DoubleArray(3 * count) { rest[it] + 0.002 * (random.nextDouble() - 0.5) }
        val inertial = DoubleArray(3 * count) { x[it] + 1e-4 * (random.nextDouble() - 0.5) }
        val expected = DoubleArray(3 * count)
        ClothEnergy(crumpled, physics, CollisionMesh.of(model.topology)).evaluate(x, StepFrame(inertial, x), expected)
        val solver = GpuSolver(gpu, crumpled, physics, SolverSettings(), PublishedWeights.load(), rest)
        gpu.write(solver.candidate, Points.pack(x))
        gpu.write(solver.inertial, Points.pack(inertial))
        val encoder = gpu.encoder()
        solver.pairs.lay(encoder)
        solver.elastic.evaluate(encoder)
        encoder.submit()
        val gradient = gpu.floats(solver.optimizer.gradient, 3 * count)
        val scale = sqrt(expected.sumOf { it * it } / expected.size)
        val worst = expected.indices.maxOf { abs(gradient[it] - expected[it]) } / scale
        println("the GPU's gradient differs from the processor's by at most $worst of its root mean square")
        // 32-bit floats: positions near 1 m are known to 1e-7 m, and the stiffest term turns that into this much force.
        assertTrue(worst < 1e-3, "the gradients differ by $worst of their root mean square")
        solver.close()
    }

    /** Two boxes side by side under the sheet, the second a little lower, as a body of two parts. */
    private fun boxes(): Collider {
        val positions = ArrayList<Double>()
        val faces = ArrayList<Int>()
        val quads = intArrayOf(0, 1, 3, 2, 4, 6, 7, 5, 0, 4, 5, 1, 2, 3, 7, 6, 0, 2, 6, 4, 1, 5, 7, 3)
        for ((box, top) in doubleArrayOf(0.999, 0.9985).withIndex()) {
            val first = positions.size / 3
            for (corner in 0 until 8) {
                positions.add(-0.02 + 0.075 * box + (if (corner and 1 == 0) 0.0 else 0.07))
                positions.add(if (corner and 2 == 0) top - 0.05 else top)
                positions.add(if (corner and 4 == 0) -0.02 else 0.09)
            }
            for (quad in 0 until 6) {
                val q = IntArray(4) { first + quads[4 * quad + it] }
                faces.addAll(listOf(q[0], q[2], q[1], q[0], q[3], q[2]))
            }
        }
        return Collider(positions.toDoubleArray(), faces.toIntArray())
    }

    @Test
    fun theBodysPushOnTheGpuIsItsPushOnTheProcessor(): GpuTestResult = gpuTest { gpu ->
        val physics = Physics()
        val collider = boxes()
        val random = Random(11)
        // The sheet lies crumpled just above the boxes, in reach of both, and has slid a little during the step.
        val x = DoubleArray(3 * count) { rest[it] + (if (it % 3 == 1) 0.002 else 0.001) * (random.nextDouble() - 0.5) }
        val started = DoubleArray(3 * count) { x[it] + 2e-5 * (random.nextDouble() - 0.5) }
        val planes = BodyPlanes(count, collider.parts)
        collider.planes(x, planes, 0.01)
        for (i in planes.held.indices) planes.held[i] = 2e-5 * (random.nextDouble() - 0.5)
        val expected = DoubleArray(3 * (count + collider.topology.vertexCount))
        val energy = ClothEnergy(model, physics, CollisionMesh.of(model.topology, collider.topology))
        energy.evaluate(x + collider.current, StepFrame(started, started + collider.current, planes), expected)
        val solver = GpuSolver(gpu, model, physics, SolverSettings(), PublishedWeights.load(), started, collider)
        gpu.write(solver.candidate, Points.pack(x))
        gpu.write(solver.inertial, Points.pack(started))
        checkNotNull(solver.body).setHeld(planes.held)
        val encoder = gpu.encoder()
        solver.evaluate(encoder)
        encoder.submit()
        val gradient = gpu.floats(solver.optimizer.gradient, 3 * count)
        val scale = sqrt((0 until 3 * count).sumOf { expected[it] * expected[it] } / (3 * count))
        val worst = (0 until 3 * count).maxOf { abs(gradient[it] - expected[it]) } / scale
        val pushed = (0 until count).count { v -> (0 until collider.parts).any { part -> depth(x, planes, v, part) > 0.0 } }
        println("with $pushed of $count vertices pushed by the body, the GPU's gradient differs by at most $worst of its root mean square")
        assertTrue(pushed > count / 4, "only $pushed vertices touch the body")
        assertTrue(worst < 1e-3, "the gradients differ by $worst of their root mean square")
        solver.close()
    }

    @Test
    fun looksForTheBodyOneAfterAnotherFindWhatEachWouldByItself(): GpuTestResult = gpuTest { gpu ->
        val physics = Physics()
        val collider = boxes()
        val random = Random(5)
        // Every vertex wanders by itself, some by micrometres a look and some by millimetres, in and out of the boxes.
        // Half of them are mostly out of reach of them.
        val x = DoubleArray(3 * count) { rest[it] + (if (it / 3 % 2 == 0) 0.02 else 0.08) * (random.nextDouble() - 0.5) }
        val started = x.copyOf()
        val speed = DoubleArray(count) { 1e-6 * 10.0.pow(3.5 * random.nextDouble()) }
        val energy = ClothEnergy(model, physics, CollisionMesh.of(model.topology, collider.topology))
        val solver = GpuSolver(gpu, model, physics, SolverSettings(), PublishedWeights.load(), started, collider)
        val planes = BodyPlanes(count, collider.parts)
        var worst = 0.0
        var reach = 0.01
        for (look in 0 until LOOKS) {
            for (i in x.indices) x[i] += 2 * speed[i / 3] * (random.nextDouble() - 0.5)
            if (look % POSE_EVERY == POSE_EVERY - 1) {
                // Once over vertices that are deeper in it then than it is looked for, and back.
                val way = if (look < LOOKS / 2) 0.014 else -0.013
                collider.moveTo(DoubleArray(collider.next.size) { collider.next[it] + way })
                checkNotNull(solver.body).send()
                // Going this fast, it is looked for further.
                reach = 1.5 * sqrt(3.0) * abs(way)
            }
            collider.planes(x, planes, reach)
            val expected = DoubleArray(3 * (count + collider.topology.vertexCount))
            energy.evaluate(x + collider.current, StepFrame(started, started + collider.current, planes), expected)
            gpu.write(solver.candidate, Points.pack(x))
            gpu.write(solver.inertial, Points.pack(started))
            val encoder = gpu.encoder()
            solver.evaluate(encoder)
            encoder.submit()
            val gradient = gpu.floats(solver.optimizer.gradient, 3 * count)
            val scale = sqrt((0 until 3 * count).sumOf { expected[it] * expected[it] } / (3 * count))
            worst = maxOf(worst, (0 until 3 * count).maxOf { abs(gradient[it] - expected[it]) } / scale)
        }
        println("after $LOOKS looks that follow one another, the GPU's gradient differs by at most $worst of its root mean square")
        assertTrue(worst < 1e-3, "the gradients differ by $worst of their root mean square")
        solver.close()
    }

    /** How deep vertex [v] is inside the contact radius of its plane on [part], m. */
    private fun depth(x: DoubleArray, planes: BodyPlanes, v: Int, part: Int): Double {
        val p = 3 * (v * planes.parts + part)
        return Physics().bodyContactRadius - (0 until 3).sumOf { (x[3 * v + it] - planes.points[p + it]) * planes.normals[p + it] }
    }

    @Test
    fun aHungSheetSagsOnTheGpuAsItSagsOnTheProcessor(): GpuTestResult = gpuTest { gpu ->
        val worst = apartAfterSteps(gpu, model, speed = 0.0)
        assertTrue(worst < CLOSE, "the sheets are $worst m apart")
    }

    @Test
    fun aHeldSheetMovesOnTheGpuAsItMovesOnTheProcessor(): GpuTestResult = gpuTest { gpu ->
        // A stay ties every vertex of its group to every other. At 30 proposals the published weights leave such a
        // step so far from solved that two runs on the processor that start 1e-7 m apart end 1e-4 m apart
        // (measured), so the two solvers are compared with the step solved further.
        val worst = apartAfterSteps(gpu, stayed, speed = 0.0, proposals = SOLVED)
        assertTrue(worst < CLOSE, "the sheets are $worst m apart")
    }

    @Test
    fun aThrownSheetFliesOnTheGpuAsItFliesOnTheProcessor(): GpuTestResult = gpuTest { gpu ->
        // Thrown fast enough to leave the reach of a search within one step, so that new searches are asked for.
        val free = ClothModel.ofRestMesh(rest, faces)
        val worst = apartAfterSteps(gpu, free, speed = 4.0)
        assertTrue(worst < CLOSE, "the sheets are $worst m apart")
    }

    @Test
    fun aSheetCarriedByABodyOfPlanesMovesOnTheGpuAsOnTheProcessor(): GpuTestResult = gpuTest { gpu ->
        // As the reference's own scenes run: the body is planes found once a step, it moves, and the list of
        // contacts is kept from step to step.
        val physics = Physics()
        val settings = SolverSettings(iterations = SOLVED, reuseContacts = true, bodyAsPlanes = true)
        val weights = PublishedWeights.load()
        val free = ClothModel.ofRestMesh(rest, faces)
        val state = ClothState(rest)
        val references = boxes()
        val collider = boxes()
        val poses = List(STEPS + 1) { step ->
            DoubleArray(collider.next.size) {
                references.next[it] + if (it % 3 ==
                    0
                ) {
                    1e-3 * step
                } else {
                    0.0
                }
            }
        }
        val reference = ClothSolver(free, physics, settings, NeuralOptimizer(LearnedOptimizer(weights)), references)
        val solver = GpuSolver(gpu, free, physics, settings, weights, rest, collider)
        var worst = 0.0
        repeat(STEPS) { step ->
            references.moveTo(poses[step], poses[step + 1])
            reference.step(state)
            collider.moveTo(poses[step], poses[step + 1])
            solver.moveCollider()
            val encoder = gpu.encoder()
            solver.step(encoder)
            encoder.submit()
            val positions = solver.positions()
            worst = maxOf(worst, (0 until 3 * count).maxOf { abs(positions[it] - state.positions[it]) })
        }
        val moved = (0 until 3 * count).maxOf { abs(state.positions[it] - rest[it]) }
        println("after $STEPS steps on a moving body the GPU's sheet is within $worst m of the processor's, having moved $moved m")
        solver.close()
        assertTrue(worst < CLOSE, "the sheets are $worst m apart")
    }

    @Test
    fun aRecordedBodyIsMovedByTheGpuAsByTheProcessor(): GpuTestResult = gpuTest { gpu ->
        // Three poses, not evenly apart, and a time step that stops between them: the body bends as it goes.
        val still = boxes().next
        val poses = FloatArray(3 * still.size) {
            val at = it % still.size
            (still[at] + it / still.size * 1e-3 * sin(20 * still[at - at % 3])).toFloat()
        }
        val motion = Motion(poses, doubleArrayOf(2.0, 2.005, 2.03))
        val physics = Physics()
        val settings = SolverSettings(iterations = SOLVED / 2, reuseContacts = true, bodyAsPlanes = true)
        val free = ClothModel.ofRestMesh(rest, faces)
        val collider = boxes()
        val weights = PublishedWeights.load()
        val byHand = GpuSolver(gpu, free, physics, settings, weights, rest, collider)
        val byItself = GpuSolver(gpu, free, physics, settings, weights, rest, boxes(), NetworkKind.of(weights.width, gpu), motion)
        var body = 0.0
        var cloth = 0.0
        // The third step is taken twice, as one that found no room for its contacts is: the body must go back for it.
        for (step in listOf(0, 1, 2, 2, 3)) {
            val from = step * physics.dt
            val to = from + physics.dt
            collider.moveTo(motion.at(from), motion.at(to))
            assertTrue(motion.stride(from, to) >= collider.stride() * (1 - 1e-9), "the body goes further than its motion says")
            byHand.moveCollider()
            gpu.encoder().also { byHand.step(it) }.submit()
            val encoder = gpu.encoder()
            checkNotNull(byItself.motion).move(encoder, from, to)
            byItself.step(encoder)
            encoder.submit()
            val apart = byItself.positions().let { other -> byHand.positions().mapIndexed { at, x -> abs(x - other[at]) } }
            cloth = maxOf(cloth, apart.take(3 * count).max())
            body = maxOf(body, apart.drop(3 * count).max())
        }
        println("a body moved by the GPU is within $body m of one moved by the processor, the cloth within $cloth m")
        byHand.close()
        byItself.close()
        // The recorded poses are 32-bit floats, which lie 6e-8 m apart where a body is half a metre from the origin. Metal reorders
        // sums, and so may lose that much: measured 4e-8 m there, and less than 1e-8 where sums are taken as written.
        assertTrue(body < 1e-7, "the bodies are $body m apart")
        assertTrue(cloth < CLOSE, "the sheets are $cloth m apart")
    }

    /** How far apart the GPU's and the processor's cloth get in [STEPS] steps, when its free vertices start at [speed] along z. */
    private suspend fun apartAfterSteps(gpu: Gpu, model: ClothModel, speed: Double, proposals: Int = SolverSettings().iterations): Double {
        val physics = Physics()
        val settings = SolverSettings(selfContact = false, iterations = proposals)
        val weights = PublishedWeights.load()
        val thrown = DoubleArray(3 * count) { if (it % 3 == 2 && !model.pinned[it / 3]) speed else 0.0 }
        val state = ClothState(rest)
        thrown.copyInto(state.velocity)
        val reference = ClothSolver(model, physics, settings, NeuralOptimizer(LearnedOptimizer(weights)))
        val solver = GpuSolver(gpu, model, physics, settings, weights, rest)
        solver.setVelocity(thrown)
        var worst = 0.0
        repeat(STEPS) {
            reference.step(state)
            val encoder = gpu.encoder()
            solver.step(encoder)
            encoder.submit()
            val positions = solver.positions()
            worst = maxOf(worst, positions.indices.maxOf { abs(positions[it] - state.positions[it]) })
        }
        val last = 3 * (count - 1)
        val travelled = sqrt((0 until 3).sumOf { (state.positions[last + it] - rest[last + it]).let { d -> d * d } })
        println("after $STEPS steps at $speed m/s the GPU's sheet is within $worst m of the processor's, having travelled $travelled m")
        solver.close()
        return worst
    }

    private suspend fun GpuSolver.positions(): DoubleArray = suspendCoroutine { waiting -> read { waiting.resume(it) } }

    private companion object {
        const val STEPS = 6

        /** How many looks for the body follow one another, and after how many it has moved. */
        const val LOOKS = 60
        const val POSE_EVERY = 20

        /**
         * Proposals in a time step that solve a held sheet's step far enough for two solvers to be compared. With half as
         * many the GPU, which adds forces up in any order, ended 4e-6 to 2.1e-5 m from the processor in 33 runs; with
         * these it ended 1.2e-6 to 2.6e-6 m from it in 19 runs.
         */
        const val SOLVED = 240

        /**
         * How near the two solvers must stay, m: a hundredth of the contact radius. They cannot agree to the last
         * digit: the network computes in 32-bit floats on the GPU, and the processor's own solve of these scenes is
         * only good to 6e-6 m (30 proposals against 60). Measured: 2e-6 to 6e-6 m on lavapipe and SwiftShader.
         */
        const val CLOSE = 2e-5
    }
}
