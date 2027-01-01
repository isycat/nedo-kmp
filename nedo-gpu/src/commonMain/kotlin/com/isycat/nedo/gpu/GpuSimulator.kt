package com.isycat.nedo.gpu

import com.isycat.nedo.sim.OptimizerWeights
import com.isycat.nedo.sim.Simulation
import com.isycat.nedo.sim.Simulator
import com.isycat.nedo.sim.Stage

/**
 * Simulates on a GPU with the learned optimizer, as [GpuSolver] does. Each look at the cloth is one round trip to
 * the GPU, however many time steps are taken before it, and the GPU goes on with the next steps meanwhile.
 *
 * On a desktop something must call [Gpu.poll] while a simulation waits for its answer, as the library's own runners
 * do. In a browser the answer arrives on its own.
 *
 * @param weights the optimizer's weights.
 * @param stepsALook how many time steps are taken between two looks at the cloth. A look costs the GPU another search and
 * the processor several copies of the cloth, in a browser about as much as a step does.
 * @param network how the network is worked. If it is not said, the ways that suit the GPU are tried on the first cloth before
 * it moves, and the fastest is kept.
 */
public class GpuSimulator internal constructor(
    private val gpu: Gpu,
    private val weights: OptimizerWeights,
    private val stepsALook: Int,
    private var network: NetworkKind?,
) : Simulator {
    public constructor(gpu: Gpu, weights: OptimizerWeights, stepsALook: Int = STEPS_A_LOOK) :
        this(gpu, weights, stepsALook, null)

    init {
        require(stepsALook >= 1) { "at least one time step is taken between two looks, not $stepsALook" }
    }

    override fun start(stage: Stage): Simulation = GpuSimulation(gpu, stage.model.vertexCount, stepsALook) {
        // Which way is the fastest may come out another way next time, and with it the last bits.
        val kind = network ?: if (stage.settings.exactRepeats) {
            NetworkKind.of(weights.width, gpu)
        } else {
            NetworkTrial(gpu, weights, stage.model).fastest().also { network = it }
        }
        GpuSolver(gpu, stage.model, stage.physics, stage.settings, weights, stage.positions, stage.collider, kind).also {
            it.pairContactStiffness = stage.pairContactStiffness
        }
    }

    internal companion object {
        /** Few enough that the cloth is still seen to move, at some milliseconds a step. */
        const val STEPS_A_LOOK = 4
    }
}
