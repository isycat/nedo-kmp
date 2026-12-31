package com.isycat.nedo.gpu

import com.isycat.nedo.sim.BodyPlanes
import com.isycat.nedo.sim.ClothEnergy
import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.sim.Collider
import com.isycat.nedo.sim.CollisionMesh
import com.isycat.nedo.sim.ContactDetector
import com.isycat.nedo.sim.ContactFilter
import com.isycat.nedo.sim.ContactSnapshot
import com.isycat.nedo.sim.History
import com.isycat.nedo.sim.LearnedOptimizer
import com.isycat.nedo.sim.OptimizerWeights
import com.isycat.nedo.sim.Physics
import com.isycat.nedo.sim.SolverSettings
import com.isycat.nedo.sim.StepFrame
import com.isycat.nedo.sim.Truncation
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Records what a solver on the GPU has before and after every proposal of a time step, and works each proposal out again
 * on the processor from the same numbers: the forces, the network's answer and the move that truncation lets through.
 *
 * Two solvers left to themselves can't be compared this closely. When new contacts are made, the learned optimizer now and
 * then overshoots, by up to a centimetre within a step, and whether it does is decided by rounding: the solver on the
 * processor does the same when its proposals are disturbed by as little as 16-bit weights disturb them. Each
 * proposal by itself has one right answer.
 */
internal class Replay(
    private val gpu: Gpu,
    private val solver: GpuSolver,
    private val model: ClothModel,
    private val physics: Physics,
    private val settings: SolverSettings,
    weights: OptimizerWeights,
    private val collider: Collider,
) : AutoCloseable {
    private val cloth = 3 * model.vertexCount
    private val mesh = CollisionMesh.of(model.topology, collider.topology)
    private val all = 3 * mesh.vertexCount
    private val planes = BodyPlanes(model.vertexCount, collider.parts)
    private val planeReach = max(0.01, 4 * physics.bodyContactRadius)
    private val energy = ClothEnergy(model, physics, mesh).also { it.pairContactStiffness = solver.pairContactStiffness }
    private val detector = ContactDetector(
        mesh,
        ContactFilter.of(model.topology, 1, model.stitches),
        settings.selfContact,
        ContactFilter.of(model.topology, settings.filterRings, model.stitches),
    )
    private val reach = settings.gamma * settings.queryRadius / 2
    private val truncation = Truncation(mesh, settings.queryRadius, settings.gamma)
    private val snapshot = ContactSnapshot(mesh.vertexCount)
    private val network = LearnedOptimizer(weights)
    private val history = History(model.vertexCount, network.initialScale)

    /** One more moment than there are proposals: the last is the end of the step. */
    private val moments = settings.iterations + 1
    private val candidates = Track(solver.candidate, Points.SIZE * mesh.vertexCount)
    private val references = Track(solver.reference, Points.SIZE * mesh.vertexCount)
    private val gradients = Track(solver.optimizer.gradient, cloth)
    private val updates = Track(solver.optimizer.update, cloth)
    private val taken = Track(solver.optimizer.lastUpdate, cloth)
    private val states = Track(solver.optimizer.state, GpuOptimizer.STATE)
    private val controls = Track(solver.search.control, GpuSearch.CONTROL_READ)
    private val tracks = listOf(candidates, references, gradients, updates, taken, states, controls)

    /** The number of the search that [snapshot] holds the pairs of. */
    private var searched = 0

    /** The largest difference of a force, as a share of the forces' root mean square or of a millinewton. */
    var force = 0.0
        private set

    /** The largest difference of a proposal, as a share of the longest there can be along its axis. */
    var proposal = 0.0
        private set

    /** The largest difference of a vertex's place after a move, m, and how many moves differ by more than [EXACT]. */
    var move = 0.0
        private set
    var inexact = 0
        private set

    /** How many proposals have been worked out again. */
    var proposals = 0
        private set

    /** What a buffer holds at every moment of a step: its first [size] numbers. */
    private inner class Track(val buffer: GpuBuffer, val size: Int) {
        val log = gpu.buffer("log", 4L * size * moments)
        private var numbers = IntArray(0)

        fun note(encoder: GpuEncoder, moment: Int): Unit = encoder.copy(buffer, log, 4L * size, 0, 4L * size * moment)

        suspend fun read() {
            numbers = gpu.ints(log, size * moments)
        }

        fun ints(moment: Int): IntArray = numbers.copyOfRange(size * moment, size * (moment + 1))

        fun floats(moment: Int): DoubleArray = DoubleArray(size) { Float.fromBits(numbers[size * moment + it]).toDouble() }

        fun points(moment: Int): DoubleArray = Points.unpack(ints(moment))
    }

    /** Takes a time step and works all of it out again. */
    suspend fun step() {
        val begun = Points.unpack(gpu.ints(solver.positions, Points.SIZE * mesh.vertexCount))
        val encoder = gpu.encoder()
        solver.step(encoder) { proposal -> tracks.forEach { it.note(encoder, proposal) } }
        tracks.forEach { it.note(encoder, settings.iterations) }
        encoder.submit()
        tracks.forEach { it.read() }
        val frame = StepFrame(Points.unpack(gpu.ints(solver.inertial, 2 * cloth)), begun, planes)
        for (moment in 0 until settings.iterations) {
            val now = candidates.points(moment)
            search(moment)
            frame.pairs = snapshot.pairs
            collider.planes(now, planes, planeReach)
            compareForces(now, frame, gradients.floats(moment))
            compareProposal(moment)
            compareMove(now, moment)
            proposals++
        }
        // The next proposal is the first of another step, and has this one's last gradient behind it.
        gradients.floats(settings.iterations - 1).copyInto(history.lastGradient)
    }

    /** Lists the pairs anew where the GPU has done so. */
    private fun search(moment: Int) {
        val number = controls.ints(moment)[GpuSearch.CONTROL_SEARCHES]
        if (number == searched) return
        searched = number
        references.points(moment).copyInto(snapshot.reference)
        detector.detect(snapshot.reference, settings.queryRadius, snapshot.pairs)
    }

    private fun compareForces(now: DoubleArray, frame: StepFrame, found: DoubleArray) {
        val expected = DoubleArray(all)
        energy.evaluate(now, frame, expected)
        val scale = max(sqrt((0 until cloth).sumOf { expected[it] * expected[it] } / cloth), LEAST_FORCE)
        force = max(force, (0 until cloth).maxOf { abs(expected[it] - found[it]) } / scale)
    }

    private fun compareProposal(moment: Int) {
        if (moment > 0) gradients.floats(moment - 1).copyInto(history.lastGradient)
        taken.floats(moment).copyInto(history.lastUpdate)
        val state = states.floats(moment)
        for (axis in 0 until 3) history.logScale[axis] = min(state[axis], ln(reach))
        val expected = DoubleArray(cloth)
        network.propose(gradients.floats(moment), history, model.pinned, model.graph, expected)
        val found = updates.floats(moment + 1)
        proposal = max(proposal, (0 until cloth).maxOf { abs(expected[it] - found[it]) / exp(history.logScale[it % 3]) })
    }

    private fun compareMove(now: DoubleArray, moment: Int) {
        val update = updates.floats(moment + 1)
        val wanted = DoubleArray(all) { if (it < cloth) now[it] + update[it] else collider.next[it - cloth] }
        val expected = DoubleArray(all)
        truncation.project(snapshot, now, wanted, expected)
        val found = candidates.points(moment + 1)
        val apart = found.indices.maxOf { abs(expected[it] - found[it]) }
        move = max(move, apart)
        if (apart > EXACT) inexact++
    }

    override fun close(): Unit = tracks.forEach { it.log.close() }

    companion object {
        /** Forces are compared as shares of no less than this, N: cloth at rest leaves nothing but rounding. */
        private const val LEAST_FORCE = 1e-3

        /** How near, m, moves are to come out the same but for the few in which two dividing planes are equally good. */
        const val EXACT = 1e-7
    }
}
