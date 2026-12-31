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
import kotlin.test.assertTrue

/** Cloth and a body that meet at several times what one search allows for in a step stay out of each other. */
class GpuFastClothTest {
    private val physics = Physics()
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
        // At 8 m/s the ball goes a third of its size in a step, and the sheets, which hold each other up, can't all make way in time.
        for ((speed, deepest) in listOf(3.0 to DEEPEST, 8.0 to 0.02)) {
            val far = 0.12
            run(
                gpu,
                "a ball at $speed m/s",
                Scene(rest, rest, turned, DoubleArray(rest.size)) { time ->
                    val gone = speed * time
                    if (gone < far) gone else maxOf(0.0, 2 * far - gone)
                },
                deepest,
            )
        }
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

    /** Cloth of the shape [rest] that starts at [start] with [velocity], and a ball that is [path] along x at each time. */
    private class Scene(
        val rest: DoubleArray,
        val start: DoubleArray,
        val faces: IntArray,
        val velocity: DoubleArray,
        val path: (Double) -> Double = { 0.0 },
    )

    private suspend fun run(gpu: Gpu, name: String, scene: Scene, allowed: Double = DEEPEST, longest: Double = LONGEST) {
        val model = ClothModel.ofRestMesh(scene.rest, scene.faces)
        val collider = Ball.collider()
        val still = collider.next.copyOf()
        fun place(collider: Collider, step: Int) {
            val along = scene.path(step * physics.dt)
            collider.moveTo(DoubleArray(still.size) { still[it] + if (it % 3 == 0) along else 0.0 })
        }

        fun inside(x: DoubleArray, step: Int): Double {
            val along = scene.path(step * physics.dt)
            return (0 until x.size / 3).maxOf { v ->
                val dx = x[3 * v] - along
                RADIUS - sqrt(dx * dx + x[3 * v + 1] * x[3 * v + 1] + x[3 * v + 2] * x[3 * v + 2])
            }
        }

        val solver = GpuSolver(gpu, model, physics, settings, PublishedWeights.load(), scene.start, collider)
        solver.setVelocity(scene.velocity)
        var deepest = 0.0
        var stretched = 1.0
        for (step in 1..STEPS) {
            place(collider, step)
            solver.moveCollider()
            val encoder = gpu.encoder()
            solver.step(encoder)
            encoder.submit()
            val found = suspendCoroutine { waiting -> solver.searched { waiting.resume(it) } }
            assertTrue(found.failure == null, "$name: ${found.failure}")
            val x = suspendCoroutine { waiting -> solver.read { waiting.resume(it) } }
            deepest = maxOf(deepest, inside(x, step))
            stretched = maxOf(stretched, stretch(x, scene.rest, model.topology.edges))
        }
        solver.close()
        println("$name: at most ${1000 * deepest} mm inside the ball, one edge in a hundred at $stretched times its length")
        assertTrue(deepest < allowed, "$name went ${1000 * deepest} mm into the ball")
        assertTrue(stretched < longest, "$name: one edge in a hundred was stretched to $stretched times its length")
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

        /** m. The ball's flat triangles alone lie up to 0.5 mm inside the ball. */
        const val DEEPEST = 0.006

        /** Rest lengths. The ball that darts at 8 m/s stretches the sheets to twice their length, and nothing else does so much. */
        const val LONGEST = 2.5
    }
}
