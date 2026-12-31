package com.isycat.nedo.gpu

import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.sim.Physics
import com.isycat.nedo.sim.SolverSettings
import com.isycat.nedo.weights.PublishedWeights
import kotlin.coroutines.resume
import kotlin.coroutines.suspendCoroutine
import kotlin.math.abs
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertTrue

/** The cloth as a renderer draws it. */
class GpuViewTest {
    /** A wavy sheet of [SIDE] vertices a side, 1 cm apart, a metre and more from the origin. */
    private val count = SIDE * SIDE
    private val start = DoubleArray(3 * count) {
        val column = it / 3 % SIDE
        val row = it / 3 / SIDE
        when (it % 3) {
            0 -> 0.3 + 0.01 * column
            1 -> 1.2 + 0.004 * sin(0.9 * column + 0.5 * row)
            else -> -0.4 + 0.01 * row
        }
    }
    private val faces = IntArray(6 * (SIDE - 1) * (SIDE - 1)).also { faces ->
        var at = 0
        for (row in 0 until SIDE - 1) {
            for (column in 0 until SIDE - 1) {
                val v = row * SIDE + column
                for (corner in intArrayOf(v, v + 1, v + SIDE, v + 1, v + SIDE + 1, v + SIDE)) faces[at++] = corner
            }
        }
    }
    private val model = ClothModel.ofRestMesh(start, faces)

    /** Thrown sideways and turning, so that a step moves and bends it. */
    private val thrown = DoubleArray(3 * count) { 0.5 + 0.2 * sin(0.7 * it) }

    /** Every vertex of the sheet, and its first column once more, as the far side of a seam is drawn. */
    private val skin = Skin(
        IntArray(count + SIDE) { if (it < count) it else (it - count) * SIDE },
        FloatArray(2 * (count + SIDE)) { 0.25f * it },
        IntArray(count + SIDE) { 0x01020304 * (it + 1) },
    )

    private fun solver(gpu: Gpu): GpuSolver =
        GpuSolver(gpu, model, Physics(), SolverSettings(selfContact = false), PublishedWeights.load(), start).also {
            it.setVelocity(thrown)
        }

    private suspend fun step(gpu: Gpu, solver: GpuSolver): DoubleArray {
        val encoder = gpu.encoder()
        solver.step(encoder)
        encoder.submit()
        return suspendCoroutine { waiting -> solver.read { waiting.resume(it) } }
    }

    private suspend fun shown(view: GpuView, back: Double = 0.0, ahead: Double = 0.0): DoubleArray {
        suspendCoroutine { waiting -> view.show(back, ahead) { waiting.resume(Unit) } }
        return view.vertices.gather(view.vertexCount, 3, GpuView.VERTEX_BYTES).map { Float.fromBits(it).toDouble() }.toDoubleArray()
    }

    /** How far what is [shown] lies from [expected], three coordinates per vertex of the solver, at most. */
    private fun apart(shown: DoubleArray, expected: (Int) -> Double): Double =
        shown.indices.maxOf { abs(shown[it] - expected(3 * skin.vertexOf[it / 3] + it % 3)) }

    /** The direction that the renderer unfolds from the two 16-bit numbers in [packed]: `decode_oct` of its mesh.wgsl. */
    private fun unfolded(packed: Int): DoubleArray {
        val x = packed.toShort() / SNORM
        val z = (packed shr 16).toShort() / SNORM
        val y = 1.0 - abs(x) - abs(z)
        val flat = if (y >=
            0.0
        ) {
            doubleArrayOf(x, z)
        } else {
            doubleArrayOf((1.0 - abs(z)) * if (x >= 0.0) 1 else -1, (1.0 - abs(x)) * if (z >= 0.0) 1 else -1)
        }
        val length = sqrt(flat[0] * flat[0] + y * y + flat[1] * flat[1])
        return doubleArrayOf(flat[0] / length, y / length, flat[1] / length)
    }

    /** The unit normal at every vertex of the sheet lying at [x]: its triangles' normals added up, each as long as its area. */
    private fun normals(x: DoubleArray): DoubleArray {
        val sums = DoubleArray(3 * count)
        for (f in 0 until faces.size / 3) {
            val (a, b, c) = IntArray(3) { 3 * faces[3 * f + it] }
            val u = DoubleArray(3) { x[b + it] - x[a + it] }
            val v = DoubleArray(3) { x[c + it] - x[a + it] }
            val normal = doubleArrayOf(u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
            for (corner in intArrayOf(a, b, c)) for (axis in 0 until 3) sums[corner + axis] += normal[axis]
        }
        return DoubleArray(3 * count) {
            val v = 3 * (it / 3)
            sums[it] / sqrt(sums[v] * sums[v] + sums[v + 1] * sums[v + 1] + sums[v + 2] * sums[v + 2])
        }
    }

    @Test
    fun theClothIsShownInTheRenderersLayout(): GpuTestResult = gpuTest { gpu ->
        val solver = solver(gpu)
        val view = GpuView(gpu, solver, skin)
        val solved = step(gpu, solver)
        val places = apart(shown(view)) { solved[it] }
        val expected = normals(solved)
        val folded = view.vertices.gather(view.vertexCount, 1, GpuView.VERTEX_BYTES, NORMAL_AT)
        val turned = folded.indices.maxOf { drawn ->
            val normal = unfolded(folded[drawn])
            (0 until 3).maxOf { abs(normal[it] - expected[3 * skin.vertexOf[drawn] + it]) }
        }
        println("drawn vertices lie within $places m of the solver's, and their normals within $turned of the sheet's")
        assertTrue(places < FLOAT, "a drawn vertex is $places m from the solver's")
        assertTrue(turned < FOLD, "a drawn normal is $turned from the sheet's")
        assertContentEquals(skin.colours, view.vertices.gather(view.vertexCount, 1, GpuView.VERTEX_BYTES, GpuView.COLOUR_AT))
        assertContentEquals(
            IntArray(skin.uv.size) { skin.uv[it].toRawBits() },
            view.vertices.gather(view.vertexCount, 2, GpuView.VERTEX_BYTES, GpuView.UV_AT),
        )
        view.close()
        solver.close()
    }

    @Test
    fun whatIsShownMayLieBetweenTwoStepsOrAheadOfTheLast(): GpuTestResult = gpuTest { gpu ->
        val solver = solver(gpu)
        val view = GpuView(gpu, solver, skin)
        val solved = step(gpu, solver)
        val moved = start.indices.maxOf { abs(solved[it] - start[it]) }
        val before = apart(shown(view, back = 1.0)) { start[it] }
        val between = apart(shown(view, back = 0.5)) { 0.5 * (start[it] + solved[it]) }
        // Carried on for one time step by its velocity, a vertex goes as far again as the step took it.
        val beyond = apart(shown(view, ahead = Physics().dt)) { 2 * solved[it] - start[it] }
        val now = apart(shown(view)) { solved[it] }
        println(
            "the step moved the sheet $moved m. Shown before it: $before m off, half way: $between, a step ahead: $beyond, as solved: $now",
        )
        assertTrue(moved > MATTERS * FLOAT, "the step moved the sheet only $moved m: the scene tests too little")
        for (off in listOf(before, between, beyond, now)) assertTrue(off < FLOAT, "what is shown is $off m off")
        view.close()
        solver.close()
    }

    private companion object {
        const val SIDE = 7

        /** Where a drawn vertex's normal is, in bytes. */
        const val NORMAL_AT = 12

        /** The largest signed 16-bit number, which stands for one. */
        const val SNORM = 32767.0

        /** How near a shown coordinate must be, m: 32-bit floats know a coordinate between 1 and 2 m to 1.2e-7 m. */
        const val FLOAT = 5e-7

        /**
         * How near a drawn normal's coordinates must be: a fold of two 16-bit numbers is known to half of 1 / 32767
         * along each, and unfolding it at most doubles that.
         */
        const val FOLD = 1e-4

        const val MATTERS = 100
    }
}
