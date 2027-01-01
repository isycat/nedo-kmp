package com.isycat.nedo.gpu

import com.isycat.nedo.parcel.Packer
import com.isycat.nedo.parcel.add
import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.sim.Collider
import com.isycat.nedo.sim.OptimizerWeights
import com.isycat.nedo.sim.Physics
import com.isycat.nedo.sim.SolverSettings
import com.isycat.nedo.sim.Stage
import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout.JAVA_INT

/**
 * Advances cloth through time on the GPU, as [com.isycat.nedo.sim.ClothSolver] does on the processor with the
 * learned optimizer: each time step minimises the step energy in [SolverSettings.iterations] proposals of the
 * network, and every move is held within reach of where contacts were last searched.
 *
 * A whole time step is recorded at once and runs without the processor. Nothing is read back unless asked for with [read],
 * or shown by a [GpuView], which copies nothing on its way to the JVM.
 *
 * It computes in 32-bit floats, and keeps each position as a whole grid cell and a small remainder.
 * [SolverSettings.tolerance] is not used: every step makes all its proposals.
 *
 * @param positions where the cloth starts, three coordinates per vertex, m.
 * @param collider a body the cloth collides with. Its vertices are numbered after the cloth's.
 */
public class GpuSolver(
    gpu: Gpu,
    private val model: ClothModel,
    physics: Physics,
    settings: SolverSettings,
    weights: OptimizerWeights,
    positions: DoubleArray,
    private val collider: Collider? = null,
) : AutoCloseable {
    private val gpu = gpu.opened
    private val size = 3 * model.vertexCount
    private val handle = lending { arena ->
        requirePositions(positions, model)
        val packer = Packer()
        packer.add(Stage(model, physics, settings, positions, collider))
        packer.add(weights)
        val sent = Sent(packer.parcel(), arena)
        val address = native {
            Native.solverOpen.invoke(this.gpu.pointer, sent.whole, sent.wholeCount, sent.numbers, sent.numberCount, it) as MemorySegment
        }
        Handle(this.gpu, "solver", address)
    }
    internal val pointer: MemorySegment get() = handle.pointer
    private val places = Answers { it.doubles(size + (collider?.current?.size ?: 0)) }
    private val rests = Answers { it.doubles(size) to it.doubles(size) }
    private val reports = Answers { it.allocate(JAVA_INT, COUNTS) to it.allocate(REASON_BYTES) }

    /**
     * How stiffly the cloth's and the collider's triangles and edges push apart, N/m, on top of the collider's push
     * on each cloth vertex. Zero, as it starts, is off. Takes hold with the next recorded step.
     */
    public var pairContactStiffness: Double = 0.0
        set(value) {
            native { Native.solverSetPairStiffness.invoke(pointer, value, it) }
            field = value
        }

    /** Changes the time step and the forces from the next recorded step on. Stitches pull as the model now says. */
    public fun set(physics: Physics): Unit = lending { arena ->
        val packer = Packer()
        packer.add(physics)
        packer.add(model.stitches.stiffness)
        packer.add(model.stitches.limit)
        val sent = Sent(packer.parcel(), arena)
        native { Native.solverSet.invoke(pointer, sent.whole, sent.wholeCount, sent.numbers, sent.numberCount, it) }
    }

    /**
     * Tells the GPU where the collider goes during the next recorded step, after [Collider.moveTo]. With
     * [SolverSettings.bodyAsPlanes] also where it is when that step begins, as [Collider.current] has it. Otherwise
     * the solve carries the collider, and the GPU knows best.
     */
    public fun moveCollider() {
        val body = collider ?: return
        lending { arena ->
            native { Native.solverMoveCollider.invoke(pointer, arena.copyOf(body.current), arena.copyOf(body.next), it) }
        }
    }

    /** Sets how fast every vertex moves, and has moved until now, three numbers each, m/s. */
    public fun setVelocity(velocity: DoubleArray) {
        require(velocity.size == size) { "${velocity.size} numbers were given for ${size / 3} vertices" }
        lending { arena -> native { Native.solverSetVelocity.invoke(pointer, arena.copyOf(velocity), it) } }
    }

    /**
     * Sets where pinned vertices are held from the next recorded step on: three coordinates per vertex of the cloth,
     * read only for pinned ones.
     */
    public fun pin(positions: DoubleArray) {
        require(positions.size == size) { "${positions.size} coordinates were given for ${size / 3} vertices" }
        lending { arena -> native { Native.solverPin.invoke(pointer, arena.copyOf(positions), it) } }
    }

    /** Records one time step. */
    public fun step(encoder: GpuEncoder) {
        native { Native.solverStep.invoke(pointer, encoder.pointer, it) }
    }

    /**
     * Records the forces that stand unbalanced on the cloth as it lies now, with inertia left out: what would still
     * move it if it were let go from rest. Friction acts as it did over the last step. [readRest] reads them.
     */
    public fun rest(encoder: GpuEncoder) {
        native { Native.solverRest.invoke(pointer, encoder.pointer, it) }
    }

    /**
     * Reads where every vertex is once the steps submitted so far have run: three coordinates each, m, the cloth's
     * vertices and then the collider's. [done] is called with them later, from [Gpu.poll].
     */
    public fun read(done: (DoubleArray) -> Unit): Unit = gpu.ask(
        places,
        call = { out, arrived -> native { Native.solverRead.invoke(pointer, out, arrived, it) } },
        done = { out -> done(out.toDoubles()) },
    )

    /**
     * Reads the forces [rest] recorded, N, and how fast the cloth moves, m/s: three numbers per cloth vertex each,
     * which [com.isycat.nedo.sim.RestRule] judges. [done] is called with them later, from [Gpu.poll].
     */
    public fun readRest(done: (forces: DoubleArray, velocity: DoubleArray) -> Unit): Unit = gpu.ask(
        rests,
        call = { (forces, velocity), arrived -> native { Native.solverReadRest.invoke(pointer, forces, velocity, arrived, it) } },
        done = { (forces, velocity) -> done(forces.toDoubles(), velocity.toDoubles()) },
    )

    /**
     * Reads what the last search for contacts found, once the steps submitted so far have run. A search that failed
     * says why, and the cloth has not moved since.
     */
    public fun searched(done: (Searched) -> Unit): Unit = gpu.ask(
        reports,
        call = { (counts, reason), arrived ->
            native { Native.solverSearched.invoke(pointer, counts, reason, REASON_BYTES.toInt(), arrived, it) }
        },
        done = { (counts, reason) ->
            val told = counts.toArray(JAVA_INT)
            val failure = if (told[6] != 0) reason.getString(0) else null
            done(Searched(told[0], told[1], told[2], failure, told[3], told[4], told[5], told[7]))
        },
    )

    override fun close(): Unit = handle.close()

    private companion object {
        const val COUNTS = 8L
        const val REASON_BYTES = 1024L
    }
}

internal fun requirePositions(positions: DoubleArray, model: ClothModel): Unit =
    require(positions.size == 3 * model.vertexCount) { "${positions.size} coordinates were given for ${model.vertexCount} vertices" }

/**
 * What the last search for contacts on the GPU found.
 *
 * @param searches how many searches there have been.
 * @param vertexPairs how many vertices and triangles lie within the search distance of each other.
 * @param edgePairs how many pairs of edges do.
 * @param failure why the search failed, if it did. Nothing has moved and no time has passed since.
 * @param steps how many time steps have been taken. One that met a failed search is not one of them.
 * @param forgotten how many touching pairs had no room to remember what they had given to friction when the last
 * step ended. Friction lets those creep, as it does every pair when it does not hold.
 * @param holding how many touching pairs remember what they have given to friction.
 * @param letGo how many times so far a vertex of a body that the solve carries came to be so far behind its pose, 4 cm, that it went
 * on through the cloth that held it. Cloth may stay caught there: take it from an earlier state, or let the body pass more gently.
 */
public class Searched(
    public val searches: Int,
    public val vertexPairs: Int,
    public val edgePairs: Int,
    public val failure: String?,
    public val steps: Int,
    public val forgotten: Int = 0,
    public val holding: Int = 0,
    public val letGo: Int = 0,
)
