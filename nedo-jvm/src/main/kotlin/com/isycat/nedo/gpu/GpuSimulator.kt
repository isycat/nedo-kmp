package com.isycat.nedo.gpu

import com.isycat.nedo.parcel.Packer
import com.isycat.nedo.parcel.add
import com.isycat.nedo.sim.OptimizerWeights
import com.isycat.nedo.sim.Simulation
import com.isycat.nedo.sim.Simulator
import com.isycat.nedo.sim.Stage
import com.isycat.nedo.sim.Standing
import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout.JAVA_INT
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.coroutines.suspendCoroutine

/**
 * Simulates on a GPU with the learned optimizer, as [GpuSolver] does. Each look at the cloth is one round trip to
 * the GPU, however many time steps are taken before it, and the GPU goes on with the next steps meanwhile.
 *
 * Something must call [Gpu.poll] while a simulation waits for its answer, as [waitFor] does.
 *
 * On the first cloth the ways to work the network that suit the GPU are tried before it moves, and the fastest is kept.
 *
 * @param weights the optimizer's weights.
 * @param stepsALook how many time steps are taken between two looks at the cloth. A look costs the GPU another search and
 * the processor several copies of the cloth.
 */
public class GpuSimulator(gpu: Gpu, weights: OptimizerWeights, stepsALook: Int = STEPS_A_LOOK) : Simulator {
    private val gpu = gpu.opened

    /** Goes when the GPU does. */
    private val handle = lending { arena ->
        val sent = Sent(Packer().apply { add(weights) }.parcel(), arena)
        val address = native {
            Native.simulatorOpen.invoke(
                this.gpu.pointer,
                stepsALook,
                sent.whole,
                sent.wholeCount,
                sent.numbers,
                sent.numberCount,
                it,
            ) as MemorySegment
        }
        Handle(this.gpu, "simulator", address)
    }

    override fun start(stage: Stage): Simulation = lending { arena ->
        requirePositions(stage.positions, stage.model)
        val sent = Sent(Packer().apply { add(stage) }.parcel(), arena)
        val address = native {
            Native.simulationOpen.invoke(
                handle.pointer,
                sent.whole,
                sent.wholeCount,
                sent.numbers,
                sent.numberCount,
                it,
            ) as MemorySegment
        }
        GpuSimulation(gpu, Handle(gpu, "simulation", address), stage.positions.size)
    }

    private companion object {
        /** Few enough that the cloth is still seen to move, at some milliseconds a step. */
        const val STEPS_A_LOOK = 4
    }
}

/** One cloth being simulated by the native library, of [size] coordinates. */
private class GpuSimulation(private val gpu: OpenGpu, private val handle: Handle, private val size: Int) : Simulation {
    private val answers = Answers { arena -> Copied(List(3) { arena.doubles(size) }, arena.allocate(JAVA_INT, 3)) }

    override suspend fun advance(): Standing = suspendCoroutine { waiting ->
        gpu.ask(
            answers,
            call = { _, arrived -> native { Native.simulationAdvance.invoke(handle.pointer, arrived, it) } },
            // Where the cloth could not advance, asking how it stands says why.
            done = { runCatching { standing(it) }.fold(waiting::resume, waiting::resumeWithException) },
        )
    }

    private fun standing(to: Copied): Standing {
        val (positions, velocity, forces) = to.vectors
        native { Native.simulationStanding.invoke(handle.pointer, positions, velocity, forces, to.counts, it) }
        val (steps, searches, pairs) = to.counts.toArray(JAVA_INT)
        return Standing(positions.toDoubles(), velocity.toDoubles(), forces.toDoubles(), steps, searches, pairs)
    }

    override fun close(): Unit = handle.close()

    /** Where the library copies how the cloth stands. */
    private class Copied(val vectors: List<MemorySegment>, val counts: MemorySegment)
}
