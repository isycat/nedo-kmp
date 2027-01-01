package com.isycat.nedo.sim

import kotlin.coroutines.Continuation
import kotlin.coroutines.EmptyCoroutineContext
import kotlin.coroutines.startCoroutine

/**
 * What a simulation is started with.
 *
 * @property positions where the cloth starts, three coordinates per vertex, m. It starts still.
 * @property collider a body the cloth collides with.
 * @property pairContactStiffness how stiffly the cloth's and the collider's triangles and edges push apart, N/m, on
 * top of the collider's push on each cloth vertex. Zero is off.
 */
public class Stage(
    public val model: ClothModel,
    public val physics: Physics,
    public val settings: SolverSettings,
    public val positions: DoubleArray,
    public val collider: Collider? = null,
    public val pairContactStiffness: Double = 0.0,
)

/**
 * How cloth stands after the time steps taken so far.
 *
 * @property positions where the cloth is, three coordinates per vertex, m.
 * @property velocity how fast it moves, three numbers per vertex, m/s.
 * @property forces the forces that stand unbalanced on it with inertia left out, three numbers per vertex, N: what
 * [RestRule] judges, with [velocity].
 * @property steps how many time steps the simulation has taken.
 * @property searches how many times contacts were searched for since the cloth was last looked at.
 * @property pairs how many pairs of primitives the last search listed as near enough to touch.
 */
public class Standing(
    public val positions: DoubleArray,
    public val velocity: DoubleArray,
    public val forces: DoubleArray,
    public val steps: Int,
    public val searches: Int,
    public val pairs: Int,
)

/** Cloth being advanced through time, on whatever computes it. Closing it frees what it holds. */
public interface Simulation : AutoCloseable {
    /**
     * Takes one or more time steps and says how the cloth stands after them. On a GPU this waits for the answer to
     * come back; on the processor it never waits.
     *
     * @throws IllegalStateException when the cloth can not be advanced, saying why.
     */
    public suspend fun advance(): Standing

    /**
     * Goes on with [settings] in place of those it was started with, from where the cloth is, and still, as when another
     * simulation is started there, but without setting anything up again. [advance] tells of steps solved so from now on. A few
     * that were under way already may come before them, and count. False, with nothing changed, where that can't be done: start another then.
     */
    public fun goOnWith(settings: SolverSettings): Boolean = false
}

/** Starts simulations: on the processor with [ProcessorSimulator], or on a GPU. */
public fun interface Simulator {
    public fun start(stage: Stage): Simulation
}

/** Simulates on the processor, in 64-bit floats, one time step at a time, with the optimizer [optimizer] makes. */
public class ProcessorSimulator(private val optimizer: () -> Optimizer) : Simulator {
    override fun start(stage: Stage): Simulation = object : Simulation {
        private val solver = ClothSolver(stage.model, stage.physics, stage.settings, optimizer(), stage.collider).also {
            it.pairContactStiffness = stage.pairContactStiffness
        }
        private val state = ClothState(stage.positions)
        private val forces = DoubleArray(stage.positions.size)

        override suspend fun advance(): Standing {
            val report = solver.step(state)
            solver.restForces(state, forces)
            return Standing(state.positions, state.velocity, forces, state.step, report.searches, report.pairs)
        }

        override fun close(): Unit = Unit
    }
}

/**
 * Runs [work] that never waits, such as a simulation on the processor, and returns what it made.
 *
 * @throws IllegalStateException when the work waits for something, as work on a GPU does.
 */
public fun <T> unwaited(work: suspend () -> T): T {
    var outcome: Result<T>? = null
    work.startCoroutine(Continuation(EmptyCoroutineContext) { outcome = it })
    return checkNotNull(outcome) { "the work waits for something, and was run as if it never did" }.getOrThrow()
}
