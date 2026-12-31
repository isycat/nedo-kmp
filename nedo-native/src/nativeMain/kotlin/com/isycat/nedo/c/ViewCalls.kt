@file:OptIn(ExperimentalForeignApi::class, ExperimentalNativeApi::class)

package com.isycat.nedo.c

import com.isycat.nedo.gpu.GpuView
import com.isycat.nedo.gpu.Skin
import kotlinx.cinterop.COpaquePointer
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.FloatVar
import kotlinx.cinterop.IntVar
import kotlinx.cinterop.get
import kotlinx.cinterop.set
import kotlin.experimental.ExperimentalNativeApi

/** Shows a solver's cloth as [count] drawn vertices: for each its vertex of the cloth, two texture coordinates and a colour. */
@CName("nedo_view_open")
public fun viewOpen(
    gpu: COpaquePointer?,
    solver: COpaquePointer?,
    vertexOf: CPointer<IntVar>?,
    uv: CPointer<FloatVar>?,
    colours: CPointer<IntVar>?,
    count: Int,
    failure: COpaquePointer?,
): COpaquePointer? = guarded(failure, null) {
    val skin = Skin(ints(vertexOf, count), FloatArray(2 * count) { checkNotNull(uv)[it] }, ints(colours, count))
    handle(GpuView(gpu.held<OpenGpu>().gpu, solver.held<OpenSolver>().solver, skin))
}

/** Where the drawn vertices are. They stay there until the view is released. */
@CName("nedo_view_vertices")
public fun viewVertices(view: COpaquePointer?, failure: COpaquePointer?): COpaquePointer? =
    guarded(failure, null) { view.held<GpuView>().vertices.pointer }

/** Brings the drawn vertices up to date. A later nedo_gpu_poll writes them, and then 1 to [arrived]. */
@CName("nedo_view_show")
public fun viewShow(view: COpaquePointer?, back: Double, ahead: Double, arrived: CPointer<IntVar>?, failure: COpaquePointer?): Unit =
    guarded(failure, Unit) { view.held<GpuView>().show(back, ahead) { checkNotNull(arrived)[0] = ARRIVED } }
