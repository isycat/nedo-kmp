@file:OptIn(ExperimentalForeignApi::class, ExperimentalAtomicApi::class)

package com.isycat.nedo.c

import com.isycat.nedo.gpu.Gpu
import com.isycat.nedo.gpu.GpuSolver
import com.isycat.nedo.sim.Simulation
import com.isycat.nedo.sim.Stage
import com.isycat.nedo.sim.Standing
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.IntVar
import kotlinx.cinterop.set
import kotlin.concurrent.atomics.AtomicReference
import kotlin.concurrent.atomics.ExperimentalAtomicApi
import kotlin.coroutines.Continuation
import kotlin.coroutines.EmptyCoroutineContext
import kotlin.coroutines.startCoroutine

/** A GPU, and what WebGPU has rejected on it that nobody has asked for yet. */
internal class OpenGpu {
    lateinit var gpu: Gpu
    private val errors = AtomicReference(emptyList<String>())

    /** Called on any thread. */
    fun reject(error: String) {
        while (true) {
            val before = errors.load()
            if (errors.compareAndSet(before, before + error)) return
        }
    }

    fun waiting(): Int = errors.load().size

    fun takeError(): String? {
        while (true) {
            val before = errors.load()
            if (before.isEmpty()) return null
            if (errors.compareAndSet(before, before.drop(1))) return before.first()
        }
    }
}

/** A solver, and what it was made from. */
internal class OpenSolver(val solver: GpuSolver, val stage: Stage) : AutoCloseable {
    override fun close(): Unit = solver.close()
}

/** A simulation, and how its cloth stood when it last advanced. */
internal class OpenSimulation(private val simulation: Simulation) : AutoCloseable {
    var last: Result<Standing>? = null
        private set

    /** Advances the cloth, and writes to [arrived] once [last] says how it stands. */
    fun advance(arrived: CPointer<IntVar>) {
        suspend { simulation.advance() }.startCoroutine(
            Continuation(EmptyCoroutineContext) {
                last = it
                arrived[0] = if (it.isSuccess) ARRIVED else FAILED
            },
        )
    }

    override fun close(): Unit = simulation.close()
}
