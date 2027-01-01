@file:OptIn(ExperimentalForeignApi::class, ExperimentalNativeApi::class)

package com.isycat.nedo.c

import com.isycat.nedo.gpu.GpuSolver
import com.isycat.nedo.parcel.physics
import com.isycat.nedo.parcel.stage
import com.isycat.nedo.parcel.weights
import kotlinx.cinterop.ByteVar
import kotlinx.cinterop.COpaquePointer
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.DoubleVar
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.IntVar
import kotlinx.cinterop.set
import kotlin.experimental.ExperimentalNativeApi

/** Makes a GpuSolver from a parcel of a stage and then the weights. */
@CName("nedo_solver_open")
public fun solverOpen(
    gpu: COpaquePointer?,
    whole: CPointer<IntVar>?,
    wholeCount: Int,
    numbers: CPointer<DoubleVar>?,
    numberCount: Int,
    failure: COpaquePointer?,
): COpaquePointer? = guarded(failure, null) {
    val parcel = unpacker(whole, wholeCount, numbers, numberCount)
    val stage = parcel.stage()
    val opened = gpu.held<OpenGpu>().gpu
    val solver = GpuSolver(opened, stage.model, stage.physics, stage.settings, parcel.weights(), stage.positions, stage.collider)
    solver.pairContactStiffness = stage.pairContactStiffness
    handle(OpenSolver(solver, stage))
}

/** Records one time step. */
@CName("nedo_solver_step")
public fun solverStep(solver: COpaquePointer?, encoder: COpaquePointer?, failure: COpaquePointer?): Unit = guarded(failure, Unit) {
    solver.held<OpenSolver>().solver.step(encoder.held())
}

/** Records the forces that stand unbalanced on the cloth, for nedo_solver_read_rest. */
@CName("nedo_solver_rest")
public fun solverRest(solver: COpaquePointer?, encoder: COpaquePointer?, failure: COpaquePointer?): Unit = guarded(failure, Unit) {
    solver.held<OpenSolver>().solver.rest(encoder.held())
}

/** Changes the time step and the forces, from a parcel of them and then of the stitches' stiffness and limit. */
@CName("nedo_solver_set")
public fun solverSet(
    solver: COpaquePointer?,
    whole: CPointer<IntVar>?,
    wholeCount: Int,
    numbers: CPointer<DoubleVar>?,
    numberCount: Int,
    failure: COpaquePointer?,
): Unit = guarded(failure, Unit) {
    val opened = solver.held<OpenSolver>()
    val parcel = unpacker(whole, wholeCount, numbers, numberCount)
    val physics = parcel.physics()
    opened.stage.model.stitches.stiffness = parcel.double()
    opened.stage.model.stitches.limit = parcel.double()
    opened.solver.set(physics)
}

/** Sets how stiffly triangles and edges push apart, N/m. */
@CName("nedo_solver_set_pair_stiffness")
public fun solverSetPairStiffness(solver: COpaquePointer?, stiffness: Double, failure: COpaquePointer?): Unit = guarded(failure, Unit) {
    solver.held<OpenSolver>().solver.pairContactStiffness = stiffness
}

/** Sets where the collider is as the next step begins and where it goes, three coordinates per vertex of it each. */
@CName("nedo_solver_move_collider")
public fun solverMoveCollider(
    solver: COpaquePointer?,
    from: CPointer<DoubleVar>?,
    to: CPointer<DoubleVar>?,
    failure: COpaquePointer?,
): Unit = guarded(failure, Unit) {
    val opened = solver.held<OpenSolver>()
    val collider = opened.stage.collider ?: return@guarded
    collider.moveTo(doubles(from, collider.current.size), doubles(to, collider.next.size))
    opened.solver.moveCollider()
}

/** Sets how fast every vertex moves, three numbers each. */
@CName("nedo_solver_set_velocity")
public fun solverSetVelocity(solver: COpaquePointer?, velocity: CPointer<DoubleVar>?, failure: COpaquePointer?): Unit =
    guarded(failure, Unit) {
        val opened = solver.held<OpenSolver>()
        opened.solver.setVelocity(doubles(velocity, opened.stage.positions.size))
    }

/** Sets where pinned vertices are held, three coordinates per vertex of the cloth. */
@CName("nedo_solver_pin")
public fun solverPin(solver: COpaquePointer?, positions: CPointer<DoubleVar>?, failure: COpaquePointer?): Unit = guarded(failure, Unit) {
    val opened = solver.held<OpenSolver>()
    opened.solver.pin(doubles(positions, opened.stage.positions.size))
}

/**
 * Asks where the vertices are, the cloth's and then the collider's. A later nedo_gpu_poll copies them to [out] and writes 1
 * to [arrived], so both must stay until then.
 */
@CName("nedo_solver_read")
public fun solverRead(solver: COpaquePointer?, out: CPointer<DoubleVar>?, arrived: CPointer<IntVar>?, failure: COpaquePointer?): Unit =
    guarded(failure, Unit) {
        solver.held<OpenSolver>().solver.read {
            it.copyTo(out)
            checkNotNull(arrived)[0] = ARRIVED
        }
    }

/** Asks for the forces nedo_solver_rest recorded and how fast the cloth moves, which arrive as nedo_solver_read's answer does. */
@CName("nedo_solver_read_rest")
public fun solverReadRest(
    solver: COpaquePointer?,
    forces: CPointer<DoubleVar>?,
    velocity: CPointer<DoubleVar>?,
    arrived: CPointer<IntVar>?,
    failure: COpaquePointer?,
): Unit = guarded(failure, Unit) {
    solver.held<OpenSolver>().solver.readRest { left, speeds ->
        left.copyTo(forces)
        speeds.copyTo(velocity)
        checkNotNull(arrived)[0] = ARRIVED
    }
}

/**
 * Asks what the last search found, which arrives as nedo_solver_read's answer does: to [counts] the searches, the pairs of
 * vertices, the pairs of edges, the steps, the pairs forgotten, the pairs that hold, and whether it failed, 1 or 0. Why it
 * failed goes to [reason], as much as [room] bytes hold.
 */
@CName("nedo_solver_searched")
public fun solverSearched(
    solver: COpaquePointer?,
    counts: CPointer<IntVar>?,
    reason: CPointer<ByteVar>?,
    room: Int,
    arrived: CPointer<IntVar>?,
    failure: COpaquePointer?,
): Unit = guarded(failure, Unit) {
    solver.held<OpenSolver>().solver.searched { found ->
        val failed = if (found.failure == null) 0 else 1
        val counted = intArrayOf(found.searches, found.vertexPairs, found.edgePairs, found.steps, found.forgotten, found.holding)
        val told = counted + failed + found.letGo
        for ((at, count) in told.withIndex()) checkNotNull(counts)[at] = count
        copyText(found.failure.orEmpty(), checkNotNull(reason), room)
        checkNotNull(arrived)[0] = ARRIVED
    }
}
