package com.isycat.nedo.gpu

import com.isycat.nedo.sim.Simulation
import com.isycat.nedo.sim.SolverSettings
import com.isycat.nedo.sim.Standing
import kotlin.coroutines.Continuation
import kotlin.coroutines.resume
import kotlin.coroutines.suspendCoroutine

/**
 * One cloth being simulated by a [GpuSolver], with work for the GPU always under way: see [GpuSimulator].
 *
 * @param count how many vertices the cloth has.
 * @param stepsALook how many time steps are taken between two looks at it.
 * @param looksAhead how many looks the GPU has work for at a time: the one that is waited for, and those after it.
 * @param make makes the solver, once it is needed.
 */
internal class GpuSimulation(
    private val gpu: Gpu,
    private val count: Int,
    private val stepsALook: Int,
    private val looksAhead: Int = LOOKS_AHEAD,
    private val make: suspend () -> GpuSolver,
) : Simulation {
    private var made: GpuSolver? = null
    private var searches = 0

    /** How many times the settings have changed. Looks at steps that were solved with earlier ones are passed over. */
    private var changes = 0

    /** How many steps the GPU was handed, less those that met a list with no room and were given up. */
    private var handed = 0
    private val underWay = ArrayDeque<Look>()

    override suspend fun advance(): Standing {
        val solver = made ?: make().also { made = it }
        var look = next(solver)
        while (look.changes < changes) look = next(solver)
        val found = look.found
        val since = found.searches - searches
        searches = found.searches
        val cloth = look.all.copyOf(3 * count)
        return Standing(cloth, look.velocity, look.forces, found.steps, since, found.vertexPairs + found.edgePairs)
    }

    override fun goOnWith(settings: SolverSettings): Boolean {
        if (made?.goOnWith(settings) != true) return false
        changes++
        return true
    }

    /** The next look at the cloth. The one after it is handed over before this one is waited for, so that the GPU never is. */
    private suspend fun next(solver: GpuSolver): Look {
        while (true) {
            while (underWay.size < looksAhead) underWay.addLast(look(solver))
            val look = underWay.first()
            look.arrives()
            if (!look.roomMade) if (solver.hasRoom(look.found)) solver.makeRoom(look.found, 0) else makeRoom(solver)
            if (look.found.failure == null) return underWay.removeFirst()
        }
    }

    /**
     * Makes room for what was found last, once nothing is under way any more. A search that had no room for what it found
     * stops the cloth where it was, so the looks since then are given up, and their steps are taken by others.
     */
    private suspend fun makeRoom(solver: GpuSolver) {
        for (look in underWay) {
            look.arrives()
            look.roomMade = true
        }
        val found = underWay.last().found
        solver.makeRoom(found, handed - found.steps)?.let { error("the cloth can not move, because contacts could not be listed: $it") }
        handed = found.steps
        while (underWay.size > 1 && underWay.last().found.failure != null) underWay.removeLast()
        if (underWay.first().found.failure != null) underWay.clear()
    }

    /** Hands over the steps up to the next look at the cloth, and asks for what it is to show. */
    private fun look(solver: GpuSolver): Look {
        val encoder = gpu.encoder()
        repeat(stepsALook) { solver.step(encoder) }
        solver.rest(encoder)
        encoder.submit()
        handed += stepsALook
        return Look(solver, changes)
    }

    override fun close() {
        made?.close()
    }

    /** What [solver] is asked for after the steps handed over last, and its settings' number of [changes]. Its answers arrive in any order. */
    private class Look(solver: GpuSolver, val changes: Int) {
        var all = DoubleArray(0)
            private set
        var forces = DoubleArray(0)
            private set
        var velocity = DoubleArray(0)
            private set
        lateinit var found: Searched
            private set

        /** Whether room has been made for what this look found too little room for. */
        var roomMade = false
        private var missing = ANSWERS
        private var waiting: Continuation<Unit>? = null

        init {
            solver.read {
                all = it
                arrived()
            }
            solver.readRest { left, speeds ->
                forces = left
                velocity = speeds
                arrived()
            }
            solver.searched {
                found = it
                arrived()
            }
        }

        private fun arrived() {
            if (--missing == 0) waiting?.resume(Unit)
        }

        suspend fun arrives() {
            if (missing > 0) suspendCoroutine { waiting = it }
        }
    }

    private companion object {
        /** What is read back at each look: where the cloth is, what rest is judged by, and what the search found. */
        const val ANSWERS = 3

        const val LOOKS_AHEAD = 2
    }
}
