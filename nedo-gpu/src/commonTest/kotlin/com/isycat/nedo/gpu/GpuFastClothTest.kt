package com.isycat.nedo.gpu

import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.sim.ClothSolver
import com.isycat.nedo.sim.ClothState
import com.isycat.nedo.sim.Collider
import com.isycat.nedo.sim.LearnedOptimizer
import com.isycat.nedo.sim.NeuralOptimizer
import com.isycat.nedo.sim.Physics
import com.isycat.nedo.sim.SolverSettings
import com.isycat.nedo.weights.PublishedWeights
import kotlin.coroutines.resume
import kotlin.coroutines.suspendCoroutine
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** Cloth and a body that meet at several times what one search allows for in a step stay out of each other. */
class GpuFastClothTest {
    /** `NEDO_RATE` has other time steps tried than the usual 300 a second, for as long. */
    private val rate = asked("NEDO_RATE")?.toInt() ?: 300
    private val physics = Physics(dt = 1.0 / rate)
    private val settings = SolverSettings(iterations = 5, queryRadius = 0.008, filterRings = 1, bodyAsPlanes = true)

    @Test
    fun sheetsThrownAtABallStayOutOfIt(): GpuTestResult = gpuTest { gpu ->
        val (rest, faces) = sheets(side = 13, spacing = 0.02)
        run(gpu, "sheets thrown", Scene(rest, rest, faces, thrown(rest.size)))
    }

    @Test
    fun sheetsOfAFineMeshThrownAtABallStayOutOfIt(): GpuTestResult = gpuTest { gpu ->
        val (rest, faces) = sheets(side = 17, spacing = 0.008)
        run(gpu, "fine sheets thrown", Scene(rest, rest, faces, thrown(rest.size)), longest = 1.5)
    }

    @Test
    fun aBallThatDartsThroughSheetsAndStopsDeadStaysOutOfThem(): GpuTestResult = gpuTest { gpu ->
        // At 8 m/s the ball goes a third of its size in a step, and the sheets, which hold each other up, can't all make way in time.
        for ((speed, deepest) in listOf(3.0 to DEEPEST, 8.0 to 0.02)) {
            run(gpu, "a ball at $speed m/s", dart(speed), deepest)
        }
    }

    /** A body that the solve carries waits for the cloth in its way, and few proposals leave it far behind. The ball is back after nine steps. */
    @Test
    fun clothMakesWayInTimeForAFastBallThatTheSolveCarries(): GpuTestResult = gpuTest { gpu ->
        run(gpu, "a ball at 8 m/s, carried", dart(8.0), settings = SolverSettings(iterations = 5), steps = 2 * HIT_STEPS)
    }

    /** Nothing holds back a body that stands still, so only the cloth shows that it flew into it. */
    @Test
    fun clothThatFliesIntoABallTakesMoreProposals(): GpuTestResult = gpuTest { gpu ->
        val (rest, faces) = sheets(side = 13, spacing = 0.02)
        val few = SolverSettings(iterations = 5, hitIterations = 0, exactRepeats = true)
        val (usual, more) = listOf(few, few.copy(hitIterations = 15)).map {
            run(
                gpu,
                "sheets thrown, up to ${maxOf(it.iterations, it.hitIterations)} proposals",
                Scene(rest, rest, faces, thrown(rest.size)),
                settings = it,
                steps = HIT_STEPS,
            )
        }
        assertTrue(!usual.x.contentEquals(more.x), "a hit took no more proposals")
    }

    /** With half of the proposals made on a coarser cloth, in steps with a hit too, the sheets stay out of the ball. */
    @Test
    fun proposalsOnACoarserClothKeepItOutOfABall(): GpuTestResult = gpuTest { gpu ->
        val settings = SolverSettings(iterations = 4, hitIterations = 30, coarse = 2)
        run(gpu, "a ball at 8 m/s, half coarse", dart(8.0), settings = settings, steps = HIT_STEPS)
    }

    @Test
    fun aStretchedTubeLetGoAroundABallStaysOutOfIt(): GpuTestResult = gpuTest { gpu ->
        val around = 30
        val high = 9
        fun tube(radius: Double) = DoubleArray(3 * around * high) {
            val angle = 2 * PI * (it / 3 / high) / around
            when (it % 3) {
                0 -> radius * cos(angle)
                1 -> 0.016 * (it / 3 % high - high / 2)
                else -> radius * sin(angle)
            }
        }
        val faces = (0 until around).flatMap { a ->
            (0 until high - 1).flatMap { h ->
                val v = a * high + h
                val beside = (a + 1) % around * high + h
                listOf(v, v + 1, beside + 1, v, beside + 1, beside)
            }
        }
        run(gpu, "a tube let go", Scene(tube(0.9 * RADIUS), tube(1.5 * RADIUS), faces.toIntArray(), DoubleArray(3 * around * high)))
    }

    /**
     * A ball at 8 m/s goes far less deep into the sheets with more proposals than the usual few, and stretches them less. One at 1 m/s
     * takes no more. Where the sheets are thrown to says little: with as many proposals it lies 9 to 32 mm apart from one GPU to another.
     */
    @Test
    fun aStepWithAFastHitTakesMoreProposals(): GpuTestResult = gpuTest { gpu ->
        // Every step searches: with lists that are kept, the run with few proposals, here to compare with, goes in deeper than any may.
        val exact = settings.copy(exactRepeats = true, hitIterations = 0, reuseContacts = false)
        val more = exact.copy(hitIterations = settings.hitIterations)
        val slow = listOf(exact, more).map { run(gpu, "a ball at 1 m/s", dart(1.0), settings = it) }
        assertTrue(slow[0].x.contentEquals(slow[1].x), "a slow hit took more proposals")
        val (few, enough) = listOf(exact, more).map {
            val name = "a ball at 8 m/s, up to ${maxOf(it.iterations, it.hitIterations)} proposals"
            run(gpu, name, dart(8.0), 0.02, settings = it, steps = HIT_STEPS)
        }
        assertTrue(
            enough.deepest < 0.5 * few.deepest,
            "more proposals let the ball ${1000 * enough.deepest} mm in, few ${1000 * few.deepest} mm",
        )
        assertTrue(enough.stretched < few.stretched, "more proposals stretched edges ${enough.stretched} times, few ${few.stretched} times")
    }

    /**
     * A ball that hits sheets head on is as near to many vertices with one triangle as with the next. Which of them a GPU meets first
     * differs from run to run, and must not matter.
     */
    @Test
    fun aFastHitRepeatsExactly(): GpuTestResult = gpuTest { gpu ->
        val usual = settings.copy(exactRepeats = true)
        for (exact in listOf(usual, usual.copy(reuseContacts = false), usual.copy(bodyAsPlanes = false))) {
            val (first, second) = List(2) { run(gpu, "a ball at 8 m/s, $it", dart(8.0), 0.02, settings = exact, steps = HIT_STEPS) }
            val other = first.x.indices.count { first.x[it] != second.x[it] }
            assertEquals(0, other, "numbers that differ with lists kept: ${exact.reuseContacts}, body as planes: ${exact.bodyAsPlanes}")
        }
    }

    /** Sheets stood on their side in the way of a ball that darts through them at [speed], m/s, and stops dead where it began. */
    private fun dart(speed: Double): Scene {
        val (flat, faces) = sheets(side = 13, spacing = 0.02)
        // Stood on their side, in the ball's way.
        val rest = DoubleArray(flat.size) {
            flat[
                if (it % 3 == 0) {
                    it + 1
                } else if (it % 3 == 1) {
                    it - 1
                } else {
                    it
                },
            ]
        }
        // Turned about, so that the triangles still face the same way as the sheets.
        val turned = IntArray(faces.size) { faces[if (it % 3 == 0) it else it - it % 3 + 3 - it % 3] }
        val far = 0.12
        return Scene(rest, rest, turned, DoubleArray(rest.size)) { time ->
            val gone = speed * time
            if (gone < far) gone else maxOf(0.0, 2 * far - gone)
        }
    }

    /** Cloth of the shape [rest] that starts at [start] with [velocity], and a ball that is [path] along x at each time. */
    private class Scene(
        val rest: DoubleArray,
        val start: DoubleArray,
        val faces: IntArray,
        val velocity: DoubleArray,
        val path: (Double) -> Double = { 0.0 },
    )

    /** Where a run left every vertex, how deep any was in the ball at the worst, m, and how far one edge in a hundred was stretched. */
    private class Ended(val x: DoubleArray, val deepest: Double, val stretched: Double)

    private suspend fun run(
        gpu: Gpu,
        name: String,
        scene: Scene,
        allowed: Double = DEEPEST,
        longest: Double = LONGEST,
        settings: SolverSettings = this.settings,
        steps: Int = STEPS,
    ): Ended {
        val model = ClothModel.ofRestMesh(scene.rest, scene.faces)
        val collider = Ball.collider()
        val still = collider.next.copyOf()
        fun ball(step: Int): DoubleArray {
            val along = scene.path(step * physics.dt)
            return DoubleArray(still.size) { still[it] + if (it % 3 == 0) along else 0.0 }
        }

        fun inside(x: DoubleArray, step: Int): Double {
            val along = scene.path(step * physics.dt)
            return (0 until x.size / 3).maxOf { v ->
                val dx = x[3 * v] - along
                RADIUS - sqrt(dx * dx + x[3 * v + 1] * x[3 * v + 1] + x[3 * v + 2] * x[3 * v + 2])
            }
        }

        val weights = weightsAsked(PublishedWeights::load)
        val solver = GpuSolver(gpu, model, physics, settings, weights, scene.start, collider, Arrangement.asked(weights.width, gpu))
        solver.setVelocity(scene.velocity)
        var x = scene.start
        var deepest = 0.0
        var stretched = 1.0
        var grown = 0
        for (step in 1..steps * rate / 300) {
            collider.moveTo(ball(step - 1), ball(step))
            solver.moveCollider()
            grown += solver.take(gpu).second
            x = suspendCoroutine { waiting -> solver.read { waiting.resume(it) } }
            deepest = maxOf(deepest, inside(x, step))
            stretched = maxOf(stretched, stretch(x, scene.rest, model.topology.edges))
        }
        solver.close()
        println(
            "$name: at most ${1000 * deepest} mm inside the ball, one edge in a hundred at $stretched times its length, lists grown $grown times",
        )
        assertTrue(deepest < allowed, "$name went ${1000 * deepest} mm into the ball")
        assertTrue(stretched < longest, "$name: one edge in a hundred was stretched to $stretched times its length")
        return Ended(x, deepest, stretched)
    }

    /** What one edge in a hundred is stretched to at least, in rest lengths. */
    private fun stretch(x: DoubleArray, rest: DoubleArray, edges: IntArray): Double {
        fun length(of: DoubleArray, e: Int) = sqrt(
            (0 until 3).sumOf {
                val along = of[3 * edges[2 * e] + it] - of[3 * edges[2 * e + 1] + it]
                along * along
            },
        )
        val all = DoubleArray(edges.size / 2) { length(x, it) / length(rest, it) }
        all.sort()
        return all[all.size * 99 / 100]
    }

    /** Three sheets of [side] by [side] vertices, 6 mm apart, the lowest just above the ball. */
    private fun sheets(side: Int, spacing: Double): Pair<DoubleArray, IntArray> {
        val each = side * side
        val x = DoubleArray(9 * each) {
            val v = it / 3 % each
            when (it % 3) {
                0 -> spacing * (v % side - side / 2)
                1 -> RADIUS + 0.008 + 0.006 * (it / 3 / each)
                else -> spacing * (v / side - side / 2)
            }
        }
        val faces = (0 until 3).flatMap { layer ->
            (0 until (side - 1) * (side - 1)).flatMap { cell ->
                val v = layer * each + cell / (side - 1) * side + cell % (side - 1)
                listOf(v, v + side, v + 1, v + 1, v + side, v + side + 1)
            }
        }
        return x to faces.toIntArray()
    }

    private fun thrown(size: Int) = DoubleArray(size) { if (it % 3 == 1) -3.0 else 0.0 }

    /** A ball around the origin, of an octahedron's triangles cut in four three times over. */
    private object Ball {
        fun collider(): Collider {
            val points = mutableListOf(
                listOf(1.0, 0.0, 0.0),
                listOf(-1.0, 0.0, 0.0),
                listOf(0.0, 1.0, 0.0),
                listOf(0.0, -1.0, 0.0),
                listOf(0.0, 0.0, 1.0),
                listOf(0.0, 0.0, -1.0),
            )
            var faces = listOf(0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5).chunked(3)
            repeat(3) {
                val halves = HashMap<Pair<Int, Int>, Int>()
                fun half(a: Int, b: Int): Int = halves.getOrPut(min(a, b) to maxOf(a, b)) {
                    val middle = points[a].zip(points[b]) { p, q -> p + q }
                    val length = sqrt(middle.sumOf { it * it })
                    points.add(middle.map { it / length })
                    points.lastIndex
                }
                faces = faces.flatMap { (a, b, c) ->
                    val (d, e, f) = listOf(half(a, b), half(b, c), half(c, a))
                    listOf(listOf(a, d, f), listOf(d, b, e), listOf(f, e, c), listOf(d, e, f))
                }
            }
            return Collider(points.flatten().map { RADIUS * it }.toDoubleArray(), faces.flatten().toIntArray())
        }
    }

    private companion object {
        const val RADIUS = 0.08
        const val STEPS = 24

        /** For how long a hit is followed: how the sheets fly on afterwards says little. */
        const val HIT_STEPS = 6

        /** m. The ball's flat triangles alone lie up to 0.5 mm inside the ball. */
        const val DEEPEST = 0.006

        /** Rest lengths. The ball that darts at 8 m/s stretches the sheets to twice their length, and nothing else does so much. */
        const val LONGEST = 2.5
    }
}
