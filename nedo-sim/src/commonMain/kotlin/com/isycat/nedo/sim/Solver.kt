package com.isycat.nedo.sim

import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/** Where a step's first guess starts from. */
public enum class Start {
    /** Where velocity alone would take the cloth. */
    INERTIAL,

    /** As [INERTIAL], plus as much of gravity's pull as the cloth was seen to follow in the last step. */
    ADAPTIVE,

    /** Where velocity and gravity would take the cloth in free fall. */
    GRAVITY,
}

/**
 * How a step is solved. The defaults are the NeDO reference's, except [hitIterations], which it does not have.
 *
 * @property iterations how many proposals the optimizer makes in one time step, at most.
 * @property hitIterations how many proposals the GPU makes in a time step in which cloth is hit fast or still flies from it, since
 * that takes more of them to settle. No more than [iterations], as in the reference, never makes any more: compare with the
 * reference at zero. A body that is not only planes waits for the cloth in its way, and needs more of them to catch up.
 * @property coarse how many proposals the GPU makes on a coarser cloth of a quarter of the vertices, the first ones of a time step, out of
 * [iterations]. Those after a hit take turns in the same way, and the last two are the full cloth's. Two out of four end as near as five on the full
 * cloth alone. Zero, as in the reference, makes none.
 * @property tolerance a time step asks for no more proposals once the largest force left on any vertex is below
 * this, N. Zero, as in the reference, always makes all of them.
 * @property queryRadius the distance within which primitives are listed as possible contacts, m. A vertex may move
 * about 0.4 of it before the list is searched again.
 * @property filterRings how far apart in the mesh two cloth primitives must be to push each other apart. See
 * [ContactFilter]. Nearer ones are still kept from passing through each other.
 * @property gamma see [Truncation].
 * @property selfContact whether cloth collides with cloth.
 * @property reuseContacts whether the list of possible contacts is kept from one time step to the next, and searched
 * again only once a vertex has gone as far as the list allows, as in the reference. Otherwise every time step begins with a search.
 * @property bodyAsPlanes whether the body is only the plane nearest each cloth vertex when the step begins, as in `Solver` of the
 * NeDO reference. The body is then where it is going from the start of the step, and only the cloth's vertices are pushed out of it.
 * That costs less, and is for fine cloth on a fast body. Off, as it is by default, the planes are found again for every proposal,
 * and the body's triangles are among the possible contacts, as in the reference's `JointBody`: no triangle of either
 * passes through the other, and the body waits for cloth in its way. That is for putting a garment on, for anything tight, and for
 * a body whose triangles are as large as the cloth's or larger. With this on, a tight garment ends passing through
 * itself or the body in hundreds of places. The README has what was measured.
 * @property exactRepeats whether the same run on the same GPU, browser and driver ends the same to the last bit. A GPU adds up
 * the forces on a vertex in another order every time, and sums of floats depend on that order. With this they are added in an
 * order that does not matter. The processor always repeats itself. Another GPU still differs in the last bits.
 */
public data class SolverSettings(
    val iterations: Int = 30,
    val queryRadius: Double = 0.02,
    val filterRings: Int = 2,
    val gamma: Double = 0.85,
    val start: Start = Start.ADAPTIVE,
    val selfContact: Boolean = true,
    val tolerance: Double = 0.0,
    val reuseContacts: Boolean = true,
    val bodyAsPlanes: Boolean = false,
    val exactRepeats: Boolean = false,
    val hitIterations: Int = if (bodyAsPlanes) 15 else 60,
    val coarse: Int = 0,
)

/** The moving state of a piece of cloth: where it is and how fast it goes. */
public class ClothState(positions: DoubleArray) {
    public val positions: DoubleArray = positions.copyOf()
    public val velocity: DoubleArray = DoubleArray(positions.size)
    public val previousVelocity: DoubleArray = DoubleArray(positions.size)

    /** How many time steps have been taken. */
    public var step: Int = 0
        internal set
}

/**
 * What one time step did.
 *
 * @property searches how many times the possible contacts were searched.
 * @property pairs how many possible contacts the last search listed.
 * @property force the largest unbalanced force on a free vertex before the last proposal, N. Zero is a solved step.
 * @property cut the share of the last proposal's movement that truncation refused, from 0 to 1.
 */
public class StepReport {
    public var searches: Int = 0
        internal set
    public var pairs: Int = 0
        internal set
    public var force: Double = 0.0
        internal set
    public var cut: Double = 0.0
        internal set
    public var iterations: Int = 0
        internal set
}

/** The energy of the step being solved, for an optimizer that wants to look beyond the gradient it is given. */
public interface StepProblem {
    public val model: ClothModel

    /** The step energy at the cloth positions [x], and its gradient into [gradient] when given. */
    public fun energy(x: DoubleArray, gradient: DoubleArray? = null): Double

    /**
     * One over about how stiffly [vertex] is held at the positions the gradient was taken at, m/N: what a linear
     * solve is scaled by.
     */
    public fun stiffnessInverse(vertex: Int): Double
}

/** Proposes how to move the cloth to lower the step energy. */
public interface Optimizer {
    /**
     * Writes a proposed move of every cloth vertex to [update], three numbers each, given the energy's [gradient] at
     * the present positions [x].
     */
    public fun propose(problem: StepProblem, x: DoubleArray, gradient: DoubleArray, update: DoubleArray)

    /** Tells the optimizer the move that was made, after truncation, and the longest move a vertex can make at once. */
    public fun taken(move: DoubleArray, longest: Double)
}

/** The learned optimizer with the memory it carries from one iteration, and one time step, to the next. */
public class NeuralOptimizer(private val network: LearnedOptimizer) : Optimizer {
    private var history: History? = null

    override fun propose(problem: StepProblem, x: DoubleArray, gradient: DoubleArray, update: DoubleArray) {
        val model = problem.model
        val memory = history ?: History(model.vertexCount, network.initialScale).also { history = it }
        network.propose(gradient, memory, model.pinned, model.graph, update)
    }

    override fun taken(move: DoubleArray, longest: Double) {
        val memory = history ?: return
        move.copyInto(memory.lastUpdate, 0, 0, memory.lastUpdate.size)
        // The step scale is held to what truncation lets a vertex move, or the two would feed each other without bound.
        for (axis in 0 until 3) memory.logScale[axis] = min(memory.logScale[axis], ln(longest))
    }

    /** Forgets what earlier iterations did, as before the first step. */
    public fun reset() {
        history = null
    }
}

/**
 * Advances cloth through time. Each step minimises the step energy with an [Optimizer], and every move the optimizer
 * proposes passes through [Truncation], so cloth that starts free of intersections with itself and the collider stays
 * free of them.
 *
 * Follows `Solver` and `JointBody` of the NeDO reference: the collider's triangles join the cloth's in one collision
 * mesh, and the collider is carried toward its next pose as far as truncation allows. With
 * [SolverSettings.bodyAsPlanes] it follows `Solver` alone.
 */
public class ClothSolver(
    override val model: ClothModel,
    public val physics: Physics,
    public val settings: SolverSettings,
    private val optimizer: Optimizer,
    public val collider: Collider? = null,
) : StepProblem {
    private val count = model.vertexCount
    public val mesh: CollisionMesh =
        if (collider == null || settings.bodyAsPlanes) {
            CollisionMesh.of(model.topology)
        } else {
            CollisionMesh.of(model.topology, collider.topology)
        }

    /** The collider, when its vertices are carried along in [mesh]. */
    private val carried = collider?.takeUnless { settings.bodyAsPlanes }
    private val energy = ClothEnergy(model, physics, mesh)

    // Every pair of cloth primitives that shares no vertex is kept from crossing. The reference leaves near neighbours
    // free to cross, as it leaves them free of contact forces. Here they keep the forces off and the guarantee on.
    private val detector = ContactDetector(
        mesh,
        ContactFilter.of(model.topology, 1, model.stitches),
        settings.selfContact,
        ContactFilter.of(model.topology, settings.filterRings, model.stitches),
    )
    private val truncation = Truncation(mesh, settings.queryRadius, settings.gamma)
    private val snapshot = ContactSnapshot(mesh.vertexCount)
    private val planes = collider?.let { BodyPlanes(count, it.parts) }
    private val heldBefore = DoubleArray(planes?.held?.size ?: 0)
    private val heldNow = DoubleArray(heldBefore.size)
    private var holds = PairHolds()
    private var holdsBefore = PairHolds()
    private val started = DoubleArray(3 * mesh.vertexCount)
    private val candidate = DoubleArray(3 * mesh.vertexCount)
    private val proposal = DoubleArray(3 * mesh.vertexCount)
    private val inertial = DoubleArray(3 * count)
    private val gradient = DoubleArray(3 * mesh.vertexCount)
    private val update = DoubleArray(3 * count)
    private val move = DoubleArray(3 * count)
    private val probe = DoubleArray(3 * mesh.vertexCount)
    private val probeGradient = DoubleArray(3 * mesh.vertexCount)
    private val frame = StepFrame(inertial, started, planes, snapshot.pairs)
    private val planeReach = max(MIN_PLANE_REACH, PLANE_REACH_RADII * physics.bodyContactRadius)

    /** How far a collider that the solve carries is looked for in this step, m: further where it goes fast over cloth. */
    private var reachNow = planeReach
    private val report = StepReport()
    private val stiffness = DoubleArray(count)
    private var stiffnessKnown = false

    /** Whether there is a list of possible contacts to go on with. */
    private var searched = false

    /** Stiffness of the penalty between cloth and collider primitives, on top of the collider's planes. Zero is off. */
    public var pairContactStiffness: Double
        get() = energy.pairContactStiffness
        set(value) {
            energy.pairContactStiffness = value
        }

    /**
     * Takes [state] one time step forward.
     *
     * @param pins where each pinned vertex is held during this step: three coordinates per vertex of the cloth, read
     * only for pinned ones. Without it they stay where they are.
     * @return what the step did. The same object is reused by the next step.
     */
    public fun step(state: ClothState, pins: DoubleArray? = null): StepReport {
        prepare(state, pins)
        report.iterations = 0
        while (report.iterations < settings.iterations) {
            if (carried != null && planes != null) carried.planes(candidate, planes, reachNow)
            energy.frictionLag = Lag.RECORD
            energy.evaluate(candidate, frame, gradient)
            energy.frictionLag = Lag.REPLAY
            stiffnessKnown = false
            report.force = residual()
            if (report.force < settings.tolerance) break
            report.iterations++
            optimizer.propose(this, candidate, gradient, update)
            for (i in 0 until 3 * count) proposal[i] = if (model.pinned[i / 3]) inertial[i] else candidate[i] + update[i]
            advance()
        }
        finish(state)
        return report
    }

    /**
     * The forces that stand unbalanced on the cloth as it lies at [state], with inertia left out: what would still
     * move it if it were let go from rest. Friction acts as it did over the last step. Written to [forces], three
     * numbers per cloth vertex, N. This is what [RestRule] judges.
     */
    public fun restForces(state: ClothState, forces: DoubleArray) {
        state.positions.copyInto(candidate)
        carried?.current?.copyInto(candidate, 3 * count)
        candidate.copyInto(started)
        for (i in 0 until 3 * count) {
            inertial[i] = state.positions[i]
            started[i] = state.positions[i] - physics.dt * state.velocity[i]
        }
        search(candidate)
        if (collider != null && planes != null) collider.planes(candidate, planes, planeReach)
        // What the contacts had given before the last step, so that friction is measured over that step once.
        planes?.held?.copyInto(heldNow)
        planes?.let { heldBefore.copyInto(it.held) }
        snapshot.pairs.take(holdsBefore)
        energy.frictionLag = Lag.NONE
        energy.evaluate(candidate, frame, gradient)
        planes?.let { heldNow.copyInto(it.held) }
        snapshot.pairs.take(holds)
        for (i in 0 until 3 * count) forces[i] = -gradient[i]
    }

    override fun energy(x: DoubleArray, gradient: DoubleArray?): Double {
        candidate.copyInto(probe)
        x.copyInto(probe, 0, 0, 3 * count)
        val value = energy.evaluate(probe, frame, if (gradient == null) null else probeGradient)
        gradient?.let { probeGradient.copyInto(it, 0, 0, 3 * count) }
        return value
    }

    override fun stiffnessInverse(vertex: Int): Double {
        if (!stiffnessKnown) {
            energy.stiffness(candidate, frame, stiffness)
            stiffnessKnown = true
        }
        return 1.0 / stiffness[vertex]
    }

    /** Sets up the step: where inertia would take the cloth, the first guess, and the contacts around it. */
    private fun prepare(state: ClothState, pins: DoubleArray?) {
        val dt = physics.dt
        val keep = exp(-physics.dampingRate * dt)
        val fall = physics.gravity * dt * dt
        state.positions.copyInto(started)
        carried?.current?.copyInto(started, 3 * count)
        started.copyInto(candidate)
        for (v in 0 until count) {
            for (axis in 0 until 3) {
                val i = 3 * v + axis
                inertial[i] = state.positions[i] + dt * keep * state.velocity[i]
                proposal[i] = inertial[i]
                if (model.pinned[v]) {
                    inertial[i] = pins?.get(i) ?: state.positions[i]
                    proposal[i] = inertial[i]
                }
            }
            if (model.pinned[v]) continue
            val y = 3 * v + 1
            proposal[y] -= when (settings.start) {
                Start.INERTIAL -> 0.0
                Start.GRAVITY -> fall
                Start.ADAPTIVE -> ((state.previousVelocity[y] - state.velocity[y]) * dt).coerceIn(0.0, fall)
            }
        }
        // The collider sets off with the first guess, so that it may be there before the first proposal. In the reference it waits.
        carried?.next?.copyInto(proposal, 3 * count)
        val rush = carried?.stride() ?: 0.0
        reachNow = if (rush > RUSH) max(planeReach, OVER * rush) else planeReach
        if (carried == null && collider != null && planes != null) {
            // Both the collider and the cloth may go their whole way before the planes are found again.
            collider.planes(candidate, planes, planeReach + collider.stride() + stride())
            stayShallow(planes)
        }
        guess()
    }

    /** How far the vertex that goes the furthest in the first guess goes, m. */
    private fun stride(): Double {
        var furthest = 0.0
        for (v in 0 until count) {
            var squared = 0.0
            for (i in 3 * v until 3 * v + 3) squared += (proposal[i] - candidate[i]) * (proposal[i] - candidate[i])
            furthest = max(furthest, squared)
        }
        return sqrt(furthest)
    }

    /**
     * Keeps the first guess of cloth that comes in fast from lying deeper inside the collider than one search lets it come back
     * from, or it may lack the moves to do so within the step. The reference has no such limit.
     */
    private fun stayShallow(planes: BodyPlanes) {
        val reach = settings.gamma * settings.queryRadius / 2
        for (plane in 0 until count * planes.parts) {
            val v = plane / planes.parts
            val above = (0 until 3).sumOf { (proposal[3 * v + it] - planes.points[3 * plane + it]) * planes.normals[3 * plane + it] }
            if (above >= -reach || model.pinned[v]) continue
            for (axis in 0 until 3) proposal[3 * v + axis] -= (above + reach) * planes.normals[3 * plane + axis]
        }
    }

    /** Takes the candidate to the first guess, which is in the proposal. */
    private fun guess() {
        report.searches = 0
        if (!settings.reuseContacts || !searched) search(candidate)
        // The first guess is reached in as many safe moves as it takes, up to a limit.
        var moves = 0
        do {
            val refresh = truncation.project(snapshot, candidate, proposal, candidate)
            if (refresh) search(candidate)
            moves++
        } while (refresh && moves < FIRST_GUESS_MOVES)
    }

    private fun search(x: DoubleArray) {
        searched = true
        x.copyInto(snapshot.reference)
        detector.detect(x, settings.queryRadius, snapshot.pairs)
        snapshot.pairs.take(holds)
        report.searches++
        report.pairs = snapshot.pairs.vertexFaceCount + snapshot.pairs.edgeEdgeCount
    }

    /** Moves the candidate toward the proposal as far as is safe, and tells the optimizer what came of it. */
    private fun advance() {
        carried?.next?.copyInto(proposal, 3 * count)
        var wanted = 0.0
        var made = 0.0
        for (i in 0 until 3 * count) {
            move[i] = candidate[i]
            wanted += (proposal[i] - candidate[i]) * (proposal[i] - candidate[i])
        }
        val refresh = truncation.project(snapshot, candidate, proposal, candidate)
        for (i in 0 until 3 * count) {
            move[i] = candidate[i] - move[i]
            made += move[i] * move[i]
        }
        report.cut = if (wanted > 0.0) 1.0 - sqrt(made / wanted) else 0.0
        if (refresh) search(candidate)
        optimizer.taken(move, truncation.radius)
    }

    /** The largest force left on a vertex that is free to move. */
    private fun residual(): Double {
        var worst = 0.0
        for (v in 0 until count) {
            if (model.pinned[v]) continue
            val i = 3 * v
            worst = max(worst, gradient[i] * gradient[i] + gradient[i + 1] * gradient[i + 1] + gradient[i + 2] * gradient[i + 2])
        }
        return sqrt(worst)
    }

    private fun finish(state: ClothState) {
        if (physics.frictionHolds) hold()
        for (i in 0 until 3 * count) {
            state.previousVelocity[i] = state.velocity[i]
            state.velocity[i] = (candidate[i] - state.positions[i]) / physics.dt
            state.positions[i] = candidate[i]
        }
        carried?.let { candidate.copyInto(it.current, 0, 3 * count, candidate.size) }
        if (carried == null) collider?.let { it.next.copyInto(it.current) }
        state.step++
    }

    /** Carries what every contact has given by the end of this step over to the next. */
    private fun hold() {
        if (collider != null && planes != null) {
            if (carried != null) carried.planes(candidate, planes, reachNow)
            planes.held.copyInto(heldBefore)
        }
        energy.hold(candidate, frame)
        val pairs = snapshot.pairs
        holdsBefore = holds.also { holds = holdsBefore }
        holds.clear()
        for (p in 0 until pairs.vertexFaceCount + pairs.edgeEdgeCount) holds.keep(pairs.key(p), pairs.held, 3 * p)
    }

    private companion object {
        /** How many safe moves the first guess may take, as in the reference. */
        const val FIRST_GUESS_MOVES = 8

        /** The collider's planes are looked for within this many contact radii, and never less than this distance, m. */
        const val PLANE_REACH_RADII = 4.0
        const val MIN_PLANE_REACH = 0.01

        /** A carried collider that goes further than this in a step, m, is looked for within [OVER] times its way. As on the GPU. */
        const val RUSH = 0.016
        const val OVER = 1.5
    }
}
