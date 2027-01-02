package com.isycat.nedo.gpu

import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.sim.Collider
import com.isycat.nedo.sim.CollisionMesh
import com.isycat.nedo.sim.OptimizerWeights
import com.isycat.nedo.sim.Physics
import com.isycat.nedo.sim.SolverSettings
import kotlin.math.exp
import kotlin.math.ln

/**
 * Advances cloth through time on the GPU, as [com.isycat.nedo.sim.ClothSolver] does on the processor with the
 * learned optimizer: each time step minimises the step energy in [SolverSettings.iterations] proposals of the
 * network, and every move is held within reach of where contacts were last searched.
 *
 * A whole time step is recorded at once and runs without the processor: where the next thing to do depends on what
 * the cloth did, the GPU decides it. Nothing is read back unless asked for with [read].
 *
 * It computes in 32-bit floats, and keeps each position as a whole grid cell and a small remainder, so that the
 * strain of a small triangle and the slide of a contact are known far more finely than a 32-bit coordinate would
 * allow. [SolverSettings.tolerance] is not used: every step makes all its proposals.
 *
 * @param positions where the cloth starts, three coordinates per vertex, m.
 * @param collider a body the cloth collides with. Its vertices are numbered after the cloth's.
 * @param network how the network is worked, which changes what a step costs and nothing else to speak of.
 * @param motion where the collider goes, if that was recorded beforehand: the GPU then moves it by itself. See
 * [GpuMotion.move].
 */
public class GpuSolver internal constructor(
    internal val gpu: Gpu,
    internal val model: ClothModel,
    physics: Physics,
    internal val settings: SolverSettings,
    weights: OptimizerWeights,
    positions: DoubleArray,
    private val collider: Collider?,
    network: NetworkKind,
    motion: Motion? = null,
) : AutoCloseable {
    public constructor(
        gpu: Gpu,
        model: ClothModel,
        physics: Physics,
        settings: SolverSettings,
        weights: OptimizerWeights,
        positions: DoubleArray,
        collider: Collider? = null,
    ) : this(gpu, model, physics, settings, weights, positions, collider, NetworkKind.of(weights.width, gpu))

    private val count = model.vertexCount
    private val bodyPoints = collider?.topology?.vertexCount ?: 0

    /** The cloth's vertices and the collider's, and how many of them the solve moves. */
    private val points = count + bodyPoints
    private val solved = if (settings.bodyAsPlanes) count else points

    /**
     * Whether a garment is being sewn together around a body. Its seams are then pulled far in every step and must not wait for a search or
     * for another move: with a corset that waited, closing took twice as many steps and it turned, and with a T-shirt six times.
     */
    private val sewing = solved > count && model.stitches.count > 0
    private val scene = Scene(gpu)
    internal val make = Passes(gpu, scene, settings.exactRepeats)
    private var holds = physics.frictionHolds
    private var dt = physics.dt

    /** How many proposals a step makes: [goOnWith] changes it. */
    private var proposals = settings.iterations

    /** Whether contacts were last searched by [rest], with nothing recorded since that moves the cloth: the next step need not search. */
    private var rested = false

    /** How many steps have been recorded, and before which of them something was last known to be fast here. */
    private var recorded = 0
    private var fastIn = NEVER

    /** Before which step cloth was last hit fast, or may have been, as far as is known here. */
    private var hitIn = NEVER

    /** Before which step a body that the solve carries last changed its way by over [HIT]: the GPU need not find out by itself. */
    private var struckIn = NEVER

    /** Whether the step being recorded begins less than some seconds after the one before which a number of steps had been recorded. */
    private val within = { step: Int, seconds: Double -> (recorded - step) * dt < seconds * (1 - NEARLY) }

    /** How far the scene lets a vertex of the body go in a move: see [MOVES_OF_HIT]. */
    private var bodyMove = Double.MAX_VALUE

    /** Whether any cloth was fast when last heard of, or may have been made fast since. */
    private var clothMayBeFast = false

    /** Where every vertex is after the steps recorded so far: the cloth's vertices, then the collider's. */
    internal val positions = gpu.buffer("positions", Points.BYTES * points)
    internal val candidate = gpu.buffer("candidate", Points.BYTES * points)
    internal val inertial = gpu.buffer("inertial", Points.BYTES * solved)
    internal val velocity = gpu.buffer("velocity", 12L * count)
    private val pins = gpu.buffer("pins", Points.BYTES * count)
    internal val wanted = gpu.buffer("wanted", Points.BYTES * points)

    /** Where every vertex was when contacts were last searched. */
    internal val reference = gpu.buffer("searched from", Points.BYTES * points + 8L * ((points + 1) / 2))

    /** Where every vertex was when the last step began. */
    internal val before = gpu.buffer("a step ago", Points.BYTES * points)
    private val firstMoves = gpu.buffer("first moves", 12L * count)
    private val hit = gpu.buffer("hit", 4L)
    private val noBody = gpu.buffer("no body", 4L)

    /** What carry.wgsl adds up over all vertices. */
    internal val carried = gpu.buffer("carried", CARRIED_BYTES)

    /** The distance within which possible contacts are listed, m. See [NARROWER]. */
    internal val query = settings.queryRadius * (if (!fine(model, settings.queryRadius)) NARROWER else 1.0)
    internal val search = GpuSearch(
        make,
        model,
        if (solved == count) CollisionMesh.of(model.topology) else CollisionMesh.of(model.topology, checkNotNull(collider).topology),
        settings.copy(queryRadius = query),
        if (solved == count) positions else positions + checkNotNull(collider).current,
        candidate,
        wanted,
        reference,
        listOf(inertial, before, carried),
    )
    private val control = search.control
    internal val optimizer = GpuOptimizer(
        make,
        weights,
        model.pinned,
        model.graph,
        control,
        network,
        GpuOptimizer.Aim(candidate, inertial, wanted).takeIf { solved == count },
    )

    /** Makes the first proposals of a step: see [SolverSettings.coarse]. */
    internal val coarse = if (settings.coarse == 0) {
        null
    } else {
        GpuCoarse(make, optimizer, weights, model.graph, network, settings.gamma * query * HALF)
    }

    /**
     * How fast every vertex went in the step before the last, and behind it what the optimizer remembered after the last whole step:
     * by the time a list is found to have no room, the proposals of that step may have moved it on.
     */
    internal val previousVelocity = gpu.buffer("previous velocity", 12L * count + optimizer.remembered)
    internal val body = collider?.let {
        GpuBody(
            make,
            it,
            count,
            candidate,
            this.positions,
            before,
            inertial,
            control,
            GpuBody.Look(
                planeReach(physics),
                settings.bodyAsPlanes,
            ),
        )
    }

    /** Moves the collider as was recorded, instead of [moveCollider]. */
    internal val motion = motion?.let {
        GpuMotion(make, it, checkNotNull(body), this.positions.takeIf { settings.bodyAsPlanes }, Points.BYTES * count)
    }
    private val near = GpuNear(make, search, solved, reference, candidate)
    internal val elastic = GpuElastic(make, model, candidate, near, inertial, this.positions, body, optimizer.gradient)
    internal val pairs = GpuPairs(
        make,
        search,
        near,
        this.positions,
        before,
        wanted,
        elastic.pushed ?: optimizer.gradient,
        early = elastic.pushed != null,
        // A table that friction does not hold with stays empty, and is made larger should friction start to hold.
        if (physics.frictionHolds) search.touchRoom(maxOf(physics.clothContactRadius, physics.bodyContactRadius)) else LEAST_HOLDS,
    )

    /**
     * How stiffly the cloth's and the collider's triangles and edges push apart, N/m, on top of the collider's push
     * on each cloth vertex. Zero, as it starts, is off. Takes hold with the next recorded step.
     */
    public var pairContactStiffness: Double = 0.0
        set(value) {
            field = value
            scene[SceneValue.PAIR_STIFFNESS] = value
            scene.write()
        }
    private val predict = make.pass(
        Shaders.PREDICT, "predict", solved, "rrrrrwww",
        this.positions, velocity, previousVelocity, optimizer.pinnedBuffer, pins, inertial, wanted, carried,
    )

    /** Carries all of the cloth along together, and the body with it where the lists hold one. */
    private val carry = listOf("carry_sum", "carry_try", "carry").map {
        val told = "const KEPT: bool = ${settings.reuseContacts};\n" + Shaders.ROOM + Shaders.CARRIED
        make.pass(told + Shaders.CARRY, it, solved, "rwwwr", wanted, reference, candidate, carried, inertial)
    }
    private val shallow = body?.takeIf { settings.bodyAsPlanes }?.let {
        val told = partsNamed(it.parts) + "const HIT: f32 = $HIT;\nconst STRIKE: f32 = $STRIKE;\n$HIT_NOTED"
        make.pass(told + Shaders.SHALLOW, "shallow", count, "rrrww", this.positions, it.planes, optimizer.pinnedBuffer, wanted, control)
    }

    /** Where a body that the solve carries was to be when the last step ended. */
    private val lastPose = gpu.buffer("last body pose", Points.BYTES * maxOf(1, points - count))

    /** Has such a body set off with the first guess, as the cloth does, so that it may be there before the first proposal. */
    private val setOff = body?.takeIf { !settings.bodyAsPlanes }?.let {
        make.pass(Shaders.SET_OFF, "set_off", points - count, "rrrww", it.pose, lastPose, this.positions, wanted, inertial)
    }

    /** Notes a hit as shallow.wgsl does, where the lists hold the body: by the cloth having held it back. */
    private val heldBack = body?.takeIf { !settings.bodyAsPlanes }?.let {
        val told = "const HIT: f32 = $HIT;\nconst FALL: f32 = $FALL;\n${HIT_NOTED}const LET_GO: f32 = $LET_GO;\n" +
            "const CONTROL_LET_GO: u32 = ${GpuSearch.CONTROL_LET_GO}u;\n"
        make.pass(
            told + Shaders.HELD_BACK, "held_back", points - count, "rrrww",
            candidate, before, it.pose, control, lastPose,
        )
    }

    /** Notes a hit by cloth that flew into something: a body that stands still is not held back. */
    private val slowed = heldBack?.let {
        make.pass("const HIT: f32 = $HIT;\n$HIT_NOTED" + Shaders.SLOWED, "slowed", count, "rrw", candidate, inertial, control)
    }
    private val weighHit = make.pass("${HIT_NOTED}const HIT_FOR: f32 = $HIT_FOR;\n" + Shaders.HIT, "weigh_hit", 1, "wr", hit, control)
    private val aim = make.pass(
        Shaders.AIM, "aim", solved, "rrrrrw",
        candidate, optimizer.update, inertial, optimizer.pinnedBuffer, body?.pose ?: noBody, wanted,
    )
    internal val firstMove = make.pass(
        COMMITTING, "commit", solved, "rwwwwwrr",
        wanted, reference, candidate, firstMoves, control, pairs.shares, inertial, before,
    )
    private val firstMoveAgain = make.counted(
        search.allowed, GpuSearch.OVER_POINTS, COMMITTING, "commit", "rwwwwwrr",
        wanted, reference, candidate, firstMoves, control, pairs.shares, inertial, before,
    )
    private val move = make.pass(
        COMMITTING, "commit", solved, "rwwwwwrr",
        wanted, reference, candidate, optimizer.lastUpdate, control, pairs.shares, inertial, before,
    )
    private val finish =
        make.pass(
            "const FAST: f32 = $FAST;\n" + Shaders.FINISH, "finish", solved, "rwwwwrrr",
            candidate, this.positions, velocity, previousVelocity, control,
            optimizer.lastGradient, optimizer.lastUpdate, optimizer.state,
        )

    init {
        require(positions.size == 3 * count) { "${positions.size} coordinates were given for $count vertices" }
        scene[SceneValue.CLOTH] = count
        scene[SceneValue.POINTS] = solved
        scene[SceneValue.FACES] = model.topology.faceCount
        scene[SceneValue.HINGES] = model.topology.hingeCount
        scene[SceneValue.STITCHES] = model.stitches.count
        scene[SceneValue.STAY_GROUPS] = model.stays.groups
        scene[SceneValue.RUN] = GpuOptimizer.run(count)
        scene[SceneValue.START] = settings.start.ordinal
        val reach = settings.gamma * query * HALF
        scene[SceneValue.REACH] = reach
        scene[SceneValue.GAMMA] = settings.gamma
        scene[SceneValue.LOG_REACH] = ln(reach)
        set(physics)
        val start = Points.pack(positions)
        gpu.write(this.positions, start)
        gpu.write(before, start)
        collider?.let {
            gpu.write(this.positions, Points.pack(it.current), offset = Points.BYTES * count)
            gpu.write(before, Points.pack(it.current), offset = Points.BYTES * count)
            gpu.write(lastPose, Points.pack(it.current))
            if (solved > count) gpu.write(inertial, Points.pack(it.current), offset = Points.BYTES * count)
        }
        gpu.write(pins, start)
        gpu.write(noBody, intArrayOf(0))
        gpu.write(hit, IntArray(1))
        gpu.write(velocity, FloatArray(3 * count))
        gpu.write(previousVelocity, FloatArray(3 * count) + optimizer.nothing())
    }

    /** Changes the time step and the forces from the next recorded step on. Stitches pull as [model] now says. */
    public fun set(physics: Physics) {
        scene[SceneValue.DT] = physics.dt
        scene[SceneValue.BODY_MOVE] = Double.MAX_VALUE
        scene[SceneValue.GRAVITY] = physics.gravity
        scene[SceneValue.KEEP] = exp(-physics.dampingRate * physics.dt)
        scene[SceneValue.STITCH_STIFFNESS] = model.stitches.stiffness
        scene[SceneValue.STITCH_LIMIT] = model.stitches.limit
        scene[SceneValue.BODY_RADIUS] = physics.bodyContactRadius
        scene[SceneValue.BODY_STIFFNESS] = physics.bodyContactStiffness
        scene[SceneValue.BODY_FRICTION] = physics.bodyFriction
        scene[SceneValue.SLIDE] = physics.frictionSpeed * physics.dt
        scene[SceneValue.PLANE_REACH] = planeReach(physics)
        scene[SceneValue.CLOTH_RADIUS] = physics.clothContactRadius
        scene[SceneValue.CLOTH_STIFFNESS] = physics.clothContactStiffness
        scene[SceneValue.CLOTH_FRICTION] = physics.clothFriction
        scene[SceneValue.EDGE_POINT] = physics.edgeEpsilon
        scene.write()
        dt = physics.dt
        body?.dt = dt
        holds = physics.frictionHolds
    }

    /**
     * Solves every step recorded from now on with [settings], the cloth starting still from where it is by then. False, with nothing changed, where more of them differs from those
     * the solver was made with than the number of proposals: another solver is needed then. No tolerance is heeded here.
     */
    public fun goOnWith(settings: SolverSettings): Boolean {
        val known = this.settings.copy(iterations = settings.iterations, tolerance = settings.tolerance)
        if (settings != known) return false
        proposals = settings.iterations
        setVelocity(DoubleArray(3 * count))
        gpu.write(previousVelocity, FloatArray(3 * count) + optimizer.nothing())
        return true
    }

    /**
     * Tells the GPU where the collider goes during the next recorded step, after [Collider.moveTo]. With
     * [SolverSettings.bodyAsPlanes] also where it is when that step begins, as [Collider.current] has it. Otherwise
     * the solve carries the collider, and the GPU knows best.
     */
    public fun moveCollider() {
        if (settings.bodyAsPlanes) collider?.let { gpu.write(positions, Points.pack(it.current), offset = Points.BYTES * count) }
        body?.send()
    }

    /** Sets how fast every vertex moves, and has moved until now, three numbers each, m/s. */
    public fun setVelocity(velocity: DoubleArray) {
        require(velocity.size == 3 * count) { "${velocity.size} numbers were given for $count vertices" }
        val speeds = FloatArray(3 * count) { velocity[it].toFloat() }
        gpu.write(this.velocity, speeds)
        val speed = furthest(velocity)
        if (speed > FAST) becameFast()
        // It may hit the body in any step now.
        if (speed > HIT) hitIn = recorded
        gpu.write(previousVelocity, speeds)
    }

    /**
     * Sets where pinned vertices are held from the next recorded step on: three coordinates per vertex of the cloth,
     * read only for pinned ones.
     */
    public fun pin(positions: DoubleArray) {
        require(positions.size == 3 * count) { "${positions.size} coordinates were given for $count vertices" }
        gpu.write(pins, Points.pack(positions))
    }

    /**
     * Reads where every vertex is once the steps submitted so far have run: three coordinates each, m, the cloth's
     * vertices and then the collider's. [done] is called with them later, as [Gpu.read] calls back.
     */
    public fun read(done: (DoubleArray) -> Unit) {
        gpu.readInts(positions, Points.SIZE * points) { done(Points.unpack(it)) }
    }

    /**
     * Reads what the last search for contacts found, once the steps submitted so far have run. A search that failed
     * says why, and the cloth has not moved since.
     */
    public fun searched(done: (Searched) -> Unit) {
        val asked = recorded
        val told = { found: Searched ->
            // A body that was fast since may have made the cloth fast.
            clothMayBeFast = search.wasFast || fastIn >= asked
            // When this arrives differs from run to run, which one that is to repeat exactly can't heed.
            if (!settings.exactRepeats) search.sinceHit?.let { hitIn = maxOf(hitIn, asked - 1 - it) }
            done(found)
        }
        // Friction that does not hold has nothing to tell.
        if (!holds) return search.report(told)
        together(
            { search.report(it) },
            { arrived: (Pair<Int, Int>) -> Unit -> pairs.held { lost, holding -> arrived(lost to holding) } },
        ) { found, held -> told(found.holding(held.first, held.second)) }
    }

    /**
     * Records the forces that stand unbalanced on the cloth as it lies now, with inertia left out: what would still
     * move it if it were let go from rest. Friction acts as it did over the last step. [readRest] reads them.
     */
    public fun rest(encoder: GpuEncoder) {
        encoder.copy(positions, candidate, positions.bytes)
        encoder.copy(positions, inertial, inertial.bytes)
        // The body stands still while rest is judged.
        if (points > count) encoder.copy(positions, before, Points.BYTES * (points - count), Points.BYTES * count, Points.BYTES * count)
        search.demand(encoder)
        search.searchIfAsked(encoder, ahead = false)
        rested = true
        evaluate(encoder, atRest = true)
    }

    /**
     * Reads the forces [rest] recorded, N, and how fast the cloth moves, m/s: three numbers per cloth vertex each,
     * which [com.isycat.nedo.sim.RestRule] judges. [done] is called with them later, as [Gpu.read] calls back.
     */
    public fun readRest(done: (forces: DoubleArray, velocity: DoubleArray) -> Unit) {
        together<FloatArray, FloatArray>(
            { gpu.read(optimizer.gradient, 3 * count, done = it) },
            { gpu.read(velocity, 3 * count, done = it) },
        ) { gradient, speeds ->
            done(DoubleArray(3 * count) { -gradient[it].toDouble() }, DoubleArray(3 * count) { speeds[it].toDouble() })
        }
    }

    /**
     * Records one time step. [proposing] is called with each proposal's number, from zero, when the gradient it starts
     * from has been recorded and can be copied.
     */
    public fun step(encoder: GpuEncoder, proposing: (Int) -> Unit = {}) {
        encoder.copy(positions, before, positions.bytes)
        val hit = mayBeHit()
        if (heldBack != null) goTogether()
        if (!holds) pairs.forget(encoder)
        predict.run(encoder)
        setOff?.run(encoder)
        encoder.copy(positions, candidate, positions.bytes)
        body?.begin(encoder)
        shallow?.run(encoder)
        val searching = search.stale || (!settings.reuseContacts && !rested)
        // Cloth alone gains nothing by being carried to a search.
        if (!searching || solved > count) carry.forEach { it.run(encoder) }
        if (searching) {
            search.demand(encoder)
            search.searchIfAsked(encoder)
        }
        rested = false
        // The first guess is reached in as many safe moves as it takes, up to a limit: a move that did not ask for a
        // search has gone as far as its contacts let it, and the moves after it do not run.
        val fast = mayBeFast()
        advance(encoder)
        repeat((if (fast) FIRST_GUESS_MOVES else SLOW_FIRST_GUESS_MOVES) - 1) {
            search.ifSearched(encoder) { advance(encoder, again = true) { firstMoveAgain.run(encoder) } }
        }
        repeat(proposals) { propose(encoder, it, ask(it, proposals), proposing) }
        heldBack?.run(encoder)
        if (hit) {
            slowed?.run(encoder)
            settleHit(encoder, proposing)
        }
        recorded++
        if (holds) {
            body?.keep(encoder)
            pairs.keep(encoder)
        }
        finish.run(encoder)
        coarse?.keep(encoder)
        if (settings.bodyAsPlanes) body?.let { encoder.copy(it.pose, positions, it.pose.bytes, toOffset = Points.BYTES * count) }
    }

    /**
     * Records the proposals that a step makes on top of the usual ones when cloth is hit fast and for some steps after, which the GPU
     * decides (hit.wgsl). Where it can't leave work out, every step gets them that has them recorded.
     */
    private fun settleHit(encoder: GpuEncoder, proposing: (Int) -> Unit) {
        if (settings.hitIterations <= proposals) return
        if (gpu.leavesOut && !within(struckIn, HIT_FOR)) weighHit.run(encoder)
        search.forget(encoder)
        // The last usual proposal is not followed by a search where the next step begins with one.
        if (!settings.reuseContacts) {
            val asking = if (heldBack == null) GpuSearch.Ask.MANY else GpuSearch.Ask.ANY
            encoder.onlyIf(hit) { search.searchIfAsked(encoder, asking, ahead = false) }
        }
        for (more in proposals until settings.hitIterations) {
            encoder.onlyIf(hit) { propose(encoder, more, ask(more, settings.hitIterations), proposing) }
        }
    }

    private fun propose(encoder: GpuEncoder, number: Int, ask: GpuSearch.Ask?, proposing: (Int) -> Unit) {
        evaluateMoved(encoder)
        proposing(number)
        val coarsely = coarse?.takeIf { goesCoarse(number) }
        coarsely?.propose(encoder) ?: optimizer.propose(encoder)
        if (coarsely != null || !optimizer.aims) aim.run(encoder)
        advance(encoder, ask = ask, ahead = false) { move.run(encoder) }
    }

    /** Whether a step's proposal [number] is for the coarser cloth. */
    private fun goesCoarse(number: Int): Boolean =
        number % proposals < settings.coarse && (number < proposals || number < settings.hitIterations - LAST_FULL)

    private fun becameFast() {
        fastIn = recorded
        clothMayBeFast = true
    }

    /**
     * Whether cloth or body may be fast in the step being recorded, as far as is known here. What only fast cloth needs is left out
     * of the others, since recording it costs time even where the GPU then does nothing. A step that is wrongly taken for a slow
     * one is as safe, but holds the cloth back.
     */
    private fun mayBeFast(): Boolean {
        if (body != null && body.stride > FAST * dt) becameFast()
        return when {
            sewing -> true
            // What was read back last depends on when it arrived, and a run that is to repeat exactly can't heed it.
            settings.exactRepeats -> gpu.leavesOut || within(fastIn, FAST_FOR)
            else -> clothMayBeFast
        }
    }

    /** Whether cloth may be hit fast in the step being recorded or was not long ago, as far as is known here. */
    private fun mayBeHit(): Boolean {
        val jolted = body != null && body.jolt() > HIT * dt
        val rushed = body != null && heldBack != null && body.stride > RUSH * dt
        if (jolted || rushed) {
            hitIn = recorded
            if (heldBack != null) {
                struckIn = recorded
                gpu.write(hit, intArrayOf(1))
            }
        }
        return within(hitIn, HIT_FOR) || (gpu.leavesOut && settings.exactRepeats)
    }

    /** Lets the vertices of a body that the solve carries go no further in a move than [MOVES_OF_HIT] says, where it hits cloth fast. */
    private fun goTogether() {
        val stride = body?.stride ?: 0.0
        val slowly = within(struckIn, HIT_FOR) && stride > FAST * dt && settings.hitIterations >= 2 * MOVES_OF_HIT
        val move = if (slowly) stride / MOVES_OF_HIT else Double.MAX_VALUE
        if (move == bodyMove) return
        bodyMove = move
        scene[SceneValue.BODY_MOVE] = move
        scene.write()
    }

    /**
     * Whose asking has the move of [proposal] followed by a search, or null for nobody's. Where every step searches as it begins, none is owed after
     * the last: the lists still have every pair that can touch, since no vertex has gone further than they allow for.
     * Hardly any proposal needs a search, since the first guess has taken cloth and body most of their way, and it can wait,
     * unless a vertex is fast. That is asked in slow steps too: cloth thrown at a ball at 3 m/s goes 6 mm into it without, not 2.
     * See also [sewing].
     */
    private fun ask(proposal: Int, proposals: Int): GpuSearch.Ask? = when {
        proposal == proposals - 1 && !settings.reuseContacts -> null
        sewing -> GpuSearch.Ask.ANY
        proposal == proposals - 1 || proposal % PATIENCE == 1 -> GpuSearch.Ask.MANY
        else -> GpuSearch.Ask.FAST
    }

    override fun close() {
        pairs.close()
        search.close()
        body?.close()
        motion?.close()
        elastic.close()
        coarse?.close()
        optimizer.close()
        make.close()
        scene.close()
        val buffers = listOf(positions, candidate, inertial, velocity, previousVelocity, pins, wanted, reference, before, firstMoves)
        (buffers + lastPose + noBody + hit + carried).forEach { it.close() }
    }

    private companion object {
        /** See SUMS in carried.wgsl. */
        const val CARRIED_BYTES = 56L

        val COMMITTING = Shaders.ROOM + Shaders.CELLS + Shaders.DRIFT + "const LET_GO: f32 = $LET_GO;\n" + Shaders.COMMIT

        /**
         * How many safe moves the first guess may take, as the reference and the processor allow. Few are needed as a rule, since
         * a search looks ahead (foresee.wgsl). A guess cut short is safe, but it holds fast cloth back.
         */
        const val FIRST_GUESS_MOVES = 8

        /** The same where nothing is fast: a move goes 2.5 mm with a search distance of 6 mm, and one after a search twice that. */
        const val SLOW_FIRST_GUESS_MOVES = 3

        /**
         * How far a search looks, as a share of the settings' search distance. A search ahead of cloth and body covers
         * nearly twice the way that the settings count on, so a shorter list lasts as long. At 8 mm most of the list are parts
         * of one piece a mesh edge apart, which 6 mm leaves out. Cloth of a fine mesh looks the whole distance: see [FINE].
         */
        const val NARROWER = 0.75

        /**
         * The mesh of a piece is fine where a vertex has less cloth to itself than this many squares of the search
         * distance. Such cloth, thrown at a body at 3 m/s, stretches and shakes when it is held within the shorter reach:
         * a grid of 8 mm does at 6 mm, one of 9 mm doesn't.
         */
        const val FINE = 1.1

        /** Whether any connected piece of [model] has a fine mesh for the search distance [query]. */
        fun fine(model: ClothModel, query: Double): Boolean {
            val faces = model.topology.faces
            val piece = IntArray(model.vertexCount) { it }
            fun first(vertex: Int): Int {
                var at = vertex
                while (piece[at] != at) {
                    piece[at] = piece[piece[at]]
                    at = piece[at]
                }
                return at
            }
            for (corner in faces.indices) piece[first(faces[corner])] = first(faces[corner - corner % 3])
            val area = DoubleArray(model.vertexCount)
            val count = IntArray(model.vertexCount)
            for (f in 0 until model.topology.faceCount) {
                val at = first(faces[3 * f])
                area[at] += model.faceArea[f]
                count[at]++
            }
            // A mesh has about two triangles to a vertex.
            return area.indices.any { count[it] > 0 && 2 * area[it] / count[it] < FINE * query * query }
        }

        /**
         * A step in which some cloth is first guessed deeper in the body than it gets at this speed, m/s, is one in which it is hit fast: see also [STRIKE]. A ball that
         * darts off at 3 m/s hits it so. In a dance, where cloth goes along with the body, the body
         * never changes its way by more than 1.7 m/s from one step to the next, though it goes at up to 3.9 m/s.
         */
        const val HIT = 2.4

        /**
         * Cloth is only hit where it goes at least this fast into the body, m/s. In a dance, where the body presses
         * it between two of its parts, it is guessed up to 9 mm deep in steps of 1/300 s, but goes in no faster than 1.5 m/s.
         */
        const val STRIKE = 2.1

        /**
         * Where the solve carries the body, cloth is hit fast in a step that leaves the body over [HIT] behind, and that grows faster than this, m/s. In a dance the body falls up to 25 mm behind, where two of its parts press cloth, but
         * no faster than 0.6 m/s.
         */
        const val FALL = 1.2

        /**
         * In how many moves, at the least, a body that the solve carries goes the way of a step in which it hits cloth fast. At 8 m/s it
         * goes two edges of its mesh in a step. Where cloth stops one vertex and its neighbours go on, the body's surface folds over
         * that cloth, and neither gets out again, however many proposals follow: what is cut of a move is cut of all of it, and
         * not only of the part that is in the way. Step by step the vertex then falls behind, up to [LET_GO]. In small moves the cloth
         * is pushed aside before any neighbour is that far ahead. In 10 moves, 3 of 6 such steps still end so, in 20 or more none of 8.
         */
        const val MOVES_OF_HIT = 30

        /** How many proposals after a hit are for the full cloth at the least, at the end. */
        const val LAST_FULL = 2

        /** For how long steps are taken with more proposals from a hit on, s. */
        const val HIT_FOR = 0.2

        /** Where shallow.wgsl notes a hit for hit.wgsl and [GpuSearch.report]. */
        const val HIT_NOTED = "const CONTROL_HIT: u32 = ${GpuSearch.CONTROL_HIT}u;\n"

        /**
         * A body or cloth that goes faster than this is fast, m/s. The search and the first guess then get more room to follow.
         */
        const val FAST = 3.6

        /** For how long cloth is taken to be fast after something was, where it can't be asked, s. */
        const val FAST_FOR = 0.1

        /** Before any step there is, and so long ago that nothing of it lasts. */
        const val NEVER = -1_000_000

        /** So small a share of a step that only rounding makes up as much. */
        const val NEARLY = 1e-6

        /** Where a search can wait, every which proposal may be followed by one. */
        const val PATIENCE = 4

        /** How many places the tables of what friction holds have while it holds nothing: a power of two. */
        const val LEAST_HOLDS = 64

        /** A vertex may go half of the share gamma of the search distance before the next search. */
        const val HALF = 0.5
    }
}

/**
 * Asks for two things at once and calls [done] when both are there. One after the other they would take two trips to the
 * GPU, and the second would see what was handed over meanwhile.
 */
private fun <A : Any, B : Any> together(first: ((A) -> Unit) -> Unit, second: ((B) -> Unit) -> Unit, done: (A, B) -> Unit) {
    var one: A? = null
    var other: B? = null
    val arrived = { one?.let { a -> other?.let { b -> done(a, b) } } }
    first {
        one = it
        arrived()
    }
    second {
        other = it
        arrived()
    }
}

/**
 * How far cloth may hold a vertex of a body back that the solve carries, m. Where the recorded figure passes through itself,
 * there is no room for the cloth between, and it holds both sides back as far as they are to go into each other, or one side
 * the whole way: an armpit goes about 5 cm into itself. A vertex further behind goes through the cloth, as all do in the
 * reference: held back without end, it would pull its triangles so long that every search finds millions of pairs. It is
 * to be rare, since the cloth does not find its way out again: with 4 cm some networks left it in the fold in every other run.
 */
internal const val LET_GO = 0.1

/**
 * A body that the solve carries may hit cloth in any step in which it goes faster than this, m/s, however evenly: only by its being
 * held back would that be known, and then it has gone past the cloth's first vertex. In a dance nothing goes over 3.9 m/s.
 */
internal const val RUSH = 4.8

/** The collider is looked for within this many contact radii, and never less than this distance, m. */
private const val PLANE_REACH_RADII = 4.0
private const val MIN_PLANE_REACH = 0.01

/** The distance within which a cloth vertex looks for the body, as the solver on the processor sets it. */
private fun planeReach(physics: Physics): Double = maxOf(MIN_PLANE_REACH, PLANE_REACH_RADII * physics.bodyContactRadius)

/**
 * From the next recorded step on only the vertices that [free] has are solved for, or all where it is null. The others go where
 * [GpuSolver.pin] says, as pinned ones do. They still push and stop the cloth around them, but no force on them is worked out.
 * Vertices that the model pins stay pinned.
 */
internal fun GpuSolver.solveOnly(free: BooleanArray?) {
    val count = model.vertexCount
    val led = free?.let { BooleanArray(count) { v -> model.pinned[v] || !free[v] } }
    gpu.write(optimizer.pinnedBuffer, IntArray(count) { if ((led ?: model.pinned)[it]) 1 else 0 })
    body?.lead(led)
    elastic.lead(led)
}

/**
 * Records the gradient of the step energy at the candidate being worked out, or [atRest] with friction measured
 * over the whole of the last step.
 */
internal fun GpuSolver.evaluate(encoder: GpuEncoder, atRest: Boolean = false) {
    pairs.lay(encoder, atRest)
    body?.look(encoder, atRest)
    if (pairs.early) pairs.push(encoder, atRest)
    elastic.evaluate(encoder, atRest)
    if (!pairs.early) pairs.push(encoder, atRest)
}

/** As [evaluate], right after a move, with the pairs that it was sifted for. */
private fun GpuSolver.evaluateMoved(encoder: GpuEncoder) {
    body?.look(encoder, solvedOnly = true)
    if (elastic.lays) {
        elastic.evaluateLaying(encoder)
    } else {
        pairs.lay(encoder, moved = true)
        if (pairs.early) pairs.push(encoder, moved = true)
        elastic.evaluate(encoder, solvedOnly = true)
    }
    if (!pairs.early) pairs.push(encoder, moved = true)
}

/**
 * Records one move of the candidate toward where it is wanted, as far as is safe, and the search that follows
 * if [ask] has it, which looks [ahead] of the cloth or not. See [GpuSearch.searchIfAsked].
 */
internal fun GpuSolver.advance(
    encoder: GpuEncoder,
    again: Boolean = false,
    ask: GpuSearch.Ask? = GpuSearch.Ask.ANY,
    ahead: Boolean = true,
    move: () -> Unit = { firstMove.run(encoder) },
) {
    pairs.divide(encoder, again)
    move()
    if (ask != null) search.searchIfAsked(encoder, ask, ahead)
}
