@file:OptIn(ExperimentalForeignApi::class, ExperimentalNativeApi::class)

package com.isycat.nedo.c

import com.isycat.nedo.gpu.GpuSimulator
import com.isycat.nedo.parcel.stage
import com.isycat.nedo.parcel.weights
import kotlinx.cinterop.COpaquePointer
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.DoubleVar
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.IntVar
import kotlinx.cinterop.set
import kotlin.experimental.ExperimentalNativeApi

/** Makes a GpuSimulator that takes [stepsALook] time steps between two looks, from a parcel of its weights. */
@CName("nedo_simulator_open")
public fun simulatorOpen(
    gpu: COpaquePointer?,
    stepsALook: Int,
    whole: CPointer<IntVar>?,
    wholeCount: Int,
    numbers: CPointer<DoubleVar>?,
    numberCount: Int,
    failure: COpaquePointer?,
): COpaquePointer? = guarded(failure, null) {
    handle(GpuSimulator(gpu.held<OpenGpu>().gpu, unpacker(whole, wholeCount, numbers, numberCount).weights(), stepsALook))
}

/** Starts a simulation from a parcel of its stage. */
@CName("nedo_simulation_open")
public fun simulationOpen(
    simulator: COpaquePointer?,
    whole: CPointer<IntVar>?,
    wholeCount: Int,
    numbers: CPointer<DoubleVar>?,
    numberCount: Int,
    failure: COpaquePointer?,
): COpaquePointer? = guarded(failure, null) {
    handle(OpenSimulation(simulator.held<GpuSimulator>().start(unpacker(whole, wholeCount, numbers, numberCount).stage())))
}

/** Advances the cloth. A later nedo_gpu_poll writes 1 to [arrived] when it has, or 2 when it can not. */
@CName("nedo_simulation_advance")
public fun simulationAdvance(simulation: COpaquePointer?, arrived: CPointer<IntVar>?, failure: COpaquePointer?): Unit =
    guarded(failure, Unit) { simulation.held<OpenSimulation>().advance(checkNotNull(arrived)) }

/**
 * Copies out how the cloth stands since it last advanced: three numbers a vertex each to [positions], [velocity] and
 * [forces], and to [counts] the steps taken, the searches since the look before, and the pairs listed.
 */
@CName("nedo_simulation_standing")
public fun simulationStanding(
    simulation: COpaquePointer?,
    positions: CPointer<DoubleVar>?,
    velocity: CPointer<DoubleVar>?,
    forces: CPointer<DoubleVar>?,
    counts: CPointer<IntVar>?,
    failure: COpaquePointer?,
): Unit = guarded(failure, Unit) {
    val standing = checkNotNull(simulation.held<OpenSimulation>().last) { "the simulation has not advanced yet" }.getOrThrow()
    standing.positions.copyTo(positions)
    standing.velocity.copyTo(velocity)
    standing.forces.copyTo(forces)
    val out = checkNotNull(counts)
    out[0] = standing.steps
    out[1] = standing.searches
    out[2] = standing.pairs
}
