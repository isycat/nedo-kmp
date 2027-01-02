package com.isycat.nedo.gpu

import com.isycat.nedo.sim.BodyPlanes
import com.isycat.nedo.sim.ClothMaterial
import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.sim.ClothSolver
import com.isycat.nedo.sim.ClothState
import com.isycat.nedo.sim.Collider
import com.isycat.nedo.sim.CollisionMesh
import com.isycat.nedo.sim.Intersections
import com.isycat.nedo.sim.LearnedOptimizer
import com.isycat.nedo.sim.MeshOrder
import com.isycat.nedo.sim.NeuralOptimizer
import com.isycat.nedo.sim.Physics
import com.isycat.nedo.sim.SolverSettings
import com.isycat.nedo.sim.Start
import com.isycat.nedo.weights.PublishedWeights
import kotlin.coroutines.resume
import kotlin.coroutines.suspendCoroutine
import kotlin.math.floor
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.time.Duration
import kotlin.time.TimeSource

/**
 * Runs an example scene of the NeDO reference on this machine's card with the reference's own settings, and says
 * what a time step costs and how far the cloth ends from the reference's saved result. It runs only when
 * `NEDO_EXAMPLE` names the scene's settings file, as in `nedo/examples/configs/two-layers.yaml`; the scene's
 * folder is found from it as the reference finds it. More settings:
 * - `NEDO_STEPS` stops it early, and `NEDO_WARM` leaves its first steps out of the timing.
 * - `NEDO_RATE` is how many steps a second has, and `NEDO_STRIDE` how many lie between two saved frames.
 * - `NEDO_ITERATIONS` changes the proposals a step.
 * - `NEDO_DEFAULTS` solves with this library's own settings instead of the reference's, except for the proposals a step.
 *   `NEDO_QUERY` then changes the distance within which possible contacts are listed, mm, and `NEDO_REUSE=1` keeps the lists
 *   from one step to the next, as long as they hold good.
 * - `NEDO_COARSE` has so many of them made on a coarser cloth, the first ones: see [SolverSettings.coarse].
 * - `NEDO_HIT_ITERATIONS` changes how many proposals a step with a fast hit makes, none more than usual unless told otherwise,
 *   or the library's own number with `NEDO_DEFAULTS`.
 * - `NEDO_PLANES=off` has the solve carry the body, as this library does unless told otherwise.
 * - `NEDO_DRAWN` prints where cloth passes through itself or the body, every so many steps.
 * - `NEDO_LISTS` checks the lists of contacts against the processor's, every so many steps.
 * - `NEDO_RESIDUAL` prints how far from solved every so many steps are.
 * - `NEDO_PROGRAMS` then runs it again, and prints what each program costs in the last so many steps by the GPU's
 *   own clock. With `NEDO_WARM` at the step before those, both times are of the same steps.
 * - `NEDO_LOOP` then has the loop of [GpuSimulator] take so many steps, and as many untimed before them. See [loop].
 * - `NEDO_REFERENCE` names the reference's `rollout.npz` of the same scene, to compare with.
 * - `NEDO_PROCESSOR` runs the solver on the processor beside it.
 * - `NEDO_CORES=off` leaves the GPU's matrix cores alone.
 * - `NEDO_HALVES=off` has the network work in 32-bit floats throughout, as the reference does on the processor.
 * - `NEDO_NETWORK` says how the network's work is shared out: see [Arrangement].
 * - `NEDO_GPU=direct` goes to the GPU without wgpu, as it does in every GPU test.
 * - `NEDO_WEIGHTS` names a file of weights for the network to work with, and not the reference's.
 * - `NEDO_OUT` names a file for the saved frames.
 * - `NEDO_LED` is a share of the cloth, its uppermost part, that is not solved for but led where a run before had it: see [solveOnly].
 *   `NEDO_LED=0` does all of that but leads nothing, to compare with.
 *
 * What this library adds to the reference's method is off here: no stays, no friction holds, no contact between the
 * cloth's triangles and the body's beyond the body's push on each vertex.
 */
class ExampleScene {
    /** Which vertices are solved for, and where the cloth was after each step, if some of it is to be led. */
    private class Led(val free: BooleanArray, val path: List<FloatArray>)

    private var led: Led? = null

    private suspend fun lead(gpu: Gpu, example: Example, steps: Int, share: Double) {
        val solver = solver(gpu, example)
        solver.setVelocity(example.velocity)
        val path = arrayListOf(FloatArray(example.start.size) { example.start[it].toFloat() })
        for (step in 1..steps) {
            walk(gpu, solver, example, step - 1, step) { _, encoder ->
                solver.step(encoder)
                encoder.submit()
            }
            val x = suspendCoroutine { waiting -> solver.read { waiting.resume(it) } }
            path += FloatArray(example.start.size) { x[it].toFloat() }
        }
        solver.close()
        val count = example.model.vertexCount
        val upper = (0 until count).sortedByDescending { example.start[3 * it + 1] }.take((share * count).toInt())
        led = Led(BooleanArray(count) { true }.also { free -> for (v in upper) free[v] = false }, path)
    }

    @Test
    fun runs(): GpuTestResult = gpuTest { card ->
        val path = setting("NEDO_EXAMPLE") ?: return@gpuTest
        val gpu = when {
            setting("NEDO_HALVES") == "off" -> WithoutHalves(card)
            setting("NEDO_CORES") == "off" -> WithoutTheCores(card)
            else -> card
        }
        val example = Example(ExamplePlan.read(path))
        val steps = minOf(example.steps, setting("NEDO_STEPS")?.toInt() ?: Int.MAX_VALUE)
        println(
            "EXAMPLE $path on ${gpu.name}, 16-bit floats ${gpu.halves}, matrix cores ${gpu.matrixCores}, teams of ${gpu.team}, unasked work ${if (gpu.leavesOut) "left out" else "looked at"}: $example, $steps steps",
        )
        setting("NEDO_LED")?.let { lead(gpu, example, steps, it.toDouble()) }
        // As the reference is timed: once the first steps have made every program and every list its room.
        val frames = run(gpu, example, steps, setting("NEDO_WARM")?.toInt() ?: 0)
        setting("NEDO_OUT")?.let { out -> writeFloats(out, frames.reduce { all, frame -> all + frame }) }
        if (setting("NEDO_PROCESSOR") != null) processor(example, steps, frames)
        setting("NEDO_PROGRAMS")?.let {
            programs(checkNotNull(clocked(card, gpu)) { "no clock to read here" }, example, steps, it.toInt())
        }
        setting("NEDO_LOOP")?.let { loop(gpu, example, it.toInt()) }
        setting("NEDO_REFERENCE")?.let { compare(frames, Npz.read(it).getValue("positions"), example, steps) }
    }

    private fun solver(gpu: Gpu, example: Example): GpuSolver {
        val weights = weightsAsked(PublishedWeights::load)
        val network = Arrangement.asked(weights.width, gpu)
        println("EXAMPLE network ${Arrangement.name(network)}")
        val plan = example.plan
        return GpuSolver(gpu, example.model, plan.physics, plan.solver, weights, example.start, example.carried, network, example.motion)
            .also { solver -> led?.let { solver.solveOnly(it.free) } }
    }

    /** Takes the steps after [taken] up to [upTo], and all that lists of contacts without room left undone again. */
    private suspend fun walk(
        gpu: Gpu,
        solver: GpuSolver,
        example: Example,
        taken: Int,
        upTo: Int,
        step: suspend (Int, GpuEncoder) -> Unit,
    ) {
        var from = taken
        while (from < upTo) {
            for (next in from + 1..upTo) {
                val encoder = gpu.encoder()
                solver.motion?.move(encoder, example.time(next - 1), example.time(next)) ?: run {
                    example.move(example.carried, next)
                    solver.moveCollider()
                }
                led?.let { solver.pin(DoubleArray(example.start.size) { i -> it.path[next][i].toDouble() }) }
                step(next, encoder)
            }
            val found = suspendCoroutine { waiting -> solver.searched { waiting.resume(it) } }
            solver.makeRoom(found, upTo - found.steps)?.let { error("contacts could not be listed: $it") }
            found.failure?.let { println("EXAMPLE room made after step ${found.steps}: $it") }
            from = found.steps
        }
    }

    /**
     * Runs the scene on the GPU and gives its saved frames. The first [warm] steps are left out of the timing.
     *
     * The processor waits where the reference does, once for all steps up to the next saved frame, to read a few numbers
     * that say whether all went well. The frames stay on the GPU until the end.
     */
    private suspend fun run(gpu: Gpu, example: Example, steps: Int, warm: Int): List<FloatArray> {
        val solver = solver(gpu, example)
        solver.setVelocity(example.velocity)
        val stride = example.plan.saveStride
        val saved = (stride..steps step stride) + if (steps % stride == 0) emptyList() else listOf(steps)
        val kept = saved.map { gpu.buffer("frame", Points.BYTES * example.model.vertexCount) }
        var began = TimeSource.Monotonic.markNow()
        var untimed = 0
        var before = 0
        var gone = IntArray(GpuSearch.CONTROL)
        var recording = Duration.ZERO
        val residual = Residual(gpu, example)
        val drawn = Drawn(example)
        for ((frame, upTo) in saved.withIndex()) {
            var recorded = TimeSource.Monotonic.markNow()
            walk(gpu, solver, example, upTo - (upTo - 1) % stride - 1, upTo) { step, encoder ->
                residual.record(solver, step, encoder)
                if (looksAt(step) && wasTaken(solver)) {
                    drawn.look(solver, step)
                    lists(gpu, solver, step)
                }
                recording += recorded.elapsedNow()
                recorded = TimeSource.Monotonic.markNow()
            }
            val keeping = gpu.encoder()
            keeping.copy(solver.positions, kept[frame], kept[frame].bytes)
            keeping.submit()
            if (upTo <= warm) {
                began = TimeSource.Monotonic.markNow()
                untimed = upTo
                before = suspendCoroutine { waiting -> solver.searched { waiting.resume(it) } }.searches
                gone = gpu.ints(solver.search.control, GpuSearch.CONTROL)
                recording = Duration.ZERO
            }
        }
        val all = began.elapsedNow()
        val timed = steps - untimed
        val found = suspendCoroutine { waiting -> solver.searched { waiting.resume(it) } }
        println(
            "EXAMPLE steps ${untimed + 1} to $steps in $all: ${all / timed} a step, ${recording / timed} of it recording, " +
                "${(found.searches - before).toDouble() / timed} searches a step, " +
                "${(
                    gpu.ints(
                        solver.search.control,
                        GpuSearch.CONTROL,
                    )[GpuSearch.CONTROL_FEW_SEARCHES] - gone[GpuSearch.CONTROL_FEW_SEARCHES]
                    ).toDouble() / timed} of them for only a few, " +
                "${residual.recorded.toDouble() / steps} proposals a step recorded in all, " +
                "at last ${found.vertexPairs} vertex pairs and ${found.edgePairs} edge pairs",
        )
        val work = gpu.ints(solver.search.control, GpuSearch.CONTROL)
        println(
            "EXAMPLE lists, in 64s of pairs a step: " + listOf("to touch", "to move", "measured", "sorted").withIndex()
                .joinToString { (kind, name) -> "$name ${(work[WORK + kind] - gone[WORK + kind]).toDouble() / timed}" },
        )
        println(
            "EXAMPLE neighbours, which the reference leaves out: ${neighbours(gpu, solver.search.vertexPairs, found.vertexPairs)} of the " +
                "vertex pairs and ${neighbours(gpu, solver.search.edgePairs, found.edgePairs)} of the edge pairs",
        )
        val frames = kept.map { example.restore(Points.unpack(gpu.ints(it, Points.SIZE * example.model.vertexCount))) }
        kept.forEach { it.close() }
        residual.close()
        solver.close()
        return frames
    }

    private fun looksAt(step: Int) = listOf("NEDO_DRAWN", "NEDO_LISTS").mapNotNull { setting(it)?.toInt() }.any { it > 0 && step % it == 0 }

    /** Whether the last step had room for its contacts. If not, it is taken again, and until then its lists are cut short and nothing has moved. */
    private suspend fun wasTaken(solver: GpuSolver): Boolean =
        suspendCoroutine { done -> solver.searched { done.resume(it) } }.failure == null

    /** Every so many steps, as `NEDO_LISTS` says, checks that no pair is missing from the lists. */
    private suspend fun lists(gpu: Gpu, solver: GpuSolver, step: Int) {
        val every = setting("NEDO_LISTS")?.toInt() ?: return
        if (step % every != 0) return
        val checked = ListCheck(gpu, solver.settings).check(
            solver,
            suspendCoroutine { done ->
                solver.searched { done.resume(it) }
            },
            "step $step",
        )
        println(
            "EXAMPLE lists after step $step have all ${checked.pairs} pairs, with ${checked.again} vertices searched for again, " +
                "after ${checked.few} searches for only a few",
        )
    }

    /** How many of the first [count] pairs in [list] do not push, being neighbours in the mesh. */
    private suspend fun neighbours(gpu: Gpu, list: GpuBuffer, count: Int): Int =
        gpu.ints(list, 2 * count).filterIndexed { index, number -> index % 2 == 1 && number and GpuSearch.PUSHES == 0 }.size

    /** Runs [steps] steps and says what each program costs in the last [timed] of them. */
    private suspend fun programs(gpu: ClockedGpu, example: Example, steps: Int, timed: Int) {
        val solver = solver(gpu, example)
        solver.setVelocity(example.velocity)
        val stride = example.plan.saveStride
        val begin = steps - timed
        check(begin >= 0) { "$steps steps have no last $timed" }
        for (taken in (0 until begin step stride) + (begin until steps step stride)) {
            gpu.on = taken >= begin
            walk(gpu, solver, example, taken, minOf(taken + stride, if (gpu.on) steps else begin)) { _, encoder ->
                solver.step(encoder)
                encoder.submit()
            }
        }
        val costs = gpu.costs()
        println(
            "EXAMPLE programs take ${costs.sumOf {
                it.time
            } / timed * TO_MILLISECONDS} ms a step in ${costs.sumOf { it.runs } / timed} runs",
        )
        for (cost in costs) {
            println(
                "EXAMPLE program ${cost.name}: ${cost.time / timed * TO_MILLISECONDS} ms a step in ${cost.runs.toDouble() / timed} runs, " +
                    "of which ${cost.worked.toDouble() / timed} had work",
            )
        }
        solver.close()
    }

    /**
     * Times [steps] steps as an app takes them with [GpuSimulator], which sees the cloth and judges its rest all along. First with a look after
     * each step that the GPU has to wait for, then as [GpuSimulator] has it. The body stands still, and
     * the network is the one [NetworkTrial] picks here, unless `NEDO_NETWORK` names one.
     */
    private suspend fun loop(gpu: Gpu, example: Example, steps: Int) {
        val weights = weightsAsked(PublishedWeights::load)
        val network = if (setting("NEDO_NETWORK") ==
            null
        ) {
            NetworkTrial(gpu, weights, example.model).fastest()
        } else {
            Arrangement.asked(weights.width, gpu)
        }
        println("EXAMPLE loop network ${Arrangement.name(network)}")
        val plan = example.plan
        for ((stepsALook, looksAhead) in listOf(1 to 1, GpuSimulator.STEPS_A_LOOK to 2)) {
            val simulation = GpuSimulation(gpu, example.model.vertexCount, stepsALook, looksAhead) {
                GpuSolver(gpu, example.model, plan.physics, plan.solver, weights, example.start, example.collider(), network)
            }
            repeat(steps / stepsALook) { simulation.advance() }
            val began = TimeSource.Monotonic.markNow()
            repeat(steps / stepsALook) { simulation.advance() }
            println("EXAMPLE loop, $stepsALook steps a look, $looksAhead looks under way: ${began.elapsedNow() / steps} a step")
            simulation.close()
        }
    }

    /** Runs the scene on the processor and says how far each of [frames] is from it. */
    private fun processor(example: Example, steps: Int, frames: List<FloatArray>) {
        val state = ClothState(example.start)
        example.velocity.copyInto(state.velocity)
        example.velocity.copyInto(state.previousVelocity)
        val collider = example.collider()
        val optimizer = NeuralOptimizer(LearnedOptimizer(weightsAsked(PublishedWeights::load)))
        val solver = ClothSolver(example.model, example.plan.physics, example.plan.solver, optimizer, collider)
        val stride = example.plan.saveStride
        for (step in 1..steps) {
            example.move(collider, step)
            val report = solver.step(state)
            if (step % stride != 0 && step != steps) continue
            val ours = frames[(step - 1) / stride]
            val theirs = example.restore(state.positions)
            val apart = DoubleArray(ours.size / 3) { v ->
                sqrt((0 until 3).sumOf { (ours[3 * v + it] - theirs[3 * v + it]).toDouble().let { d -> d * d } })
            }
            println(
                "EXAMPLE step $step: mean ${apart.average() * MILLIMETRES} mm and at most ${apart.max() * MILLIMETRES} mm " +
                    "from the processor, which listed ${report.pairs} pairs",
            )
        }
    }

    /**
     * Says how far each saved frame is from the reference's frame of the same time step, and what shape both are in after
     * [SHAPE_AFTER] steps, or at the end of a shorter run. Folds soon fall another way when the start differs by next to nothing, but the shape stays the same.
     */
    private fun compare(frames: List<FloatArray>, reference: NumpyArray, example: Example, steps: Int) {
        val stride = example.plan.saveStride
        val theirs = checkNotNull(reference.floats)
        val vertices = reference.shape[1]
        // The reference's first frame is the start, before any step.
        for (frame in frames.indices.filter { (it + 1) % REPORT_EVERY == 0 || it == frames.lastIndex || it < FIRST_FRAMES }) {
            if (frame + 1 >= reference.shape[0] || (frame + 1) * stride > steps) break
            val ours = frames[frame]
            var sum = 0.0
            var worst = 0.0
            for (v in 0 until vertices) {
                var squared = 0.0
                for (axis in 0 until 3) {
                    val apart = ours[3 * v + axis] - theirs[3 * ((frame + 1) * vertices + v) + axis]
                    squared += apart.toDouble() * apart
                }
                sum += sqrt(squared)
                worst = maxOf(worst, sqrt(squared))
            }
            println(
                "EXAMPLE step ${(frame + 1) * stride}: mean ${sum / vertices * MILLIMETRES} mm and at most ${worst * MILLIMETRES} mm from the reference",
            )
        }
        val last = minOf(frames.size, reference.shape[0] - 1, SHAPE_AFTER / stride)
        val step = minOf(last * stride, steps)
        println("EXAMPLE shape at step $step, ours: ${example.shape(frames[last - 1], step)}")
        val there = theirs.copyOfRange(3 * vertices * last, 3 * vertices * (last + 1))
        println("EXAMPLE shape at step $step, the reference's: ${example.shape(there, step)}")
    }

    private companion object {
        const val REPORT_EVERY = 10

        /** Where the GPU counts how much there was to go through. See cells.wgsl. */
        const val WORK = 11
        const val FIRST_FRAMES = 3
        const val SHAPE_AFTER = 300
        const val TO_MILLISECONDS = 1e-6
        const val MILLIMETRES = 1e3
    }
}

private fun setting(name: String): String? = asked(name)

/**
 * Every so many steps, as `NEDO_DRAWN` says, counts where the cloth as it would be drawn passes through itself or the body. The body is
 * taken as the solver has it, which waits for cloth in its way, and then as the scene moves it.
 */
private class Drawn(private val example: Example) {
    private val every = setting("NEDO_DRAWN")?.toInt() ?: 0
    private val selves by lazy { Intersections(CollisionMesh.of(example.model.topology)) }
    private val meetings by lazy { Intersections(CollisionMesh.of(example.model.topology, example.carried.topology)) }
    private val told by lazy { example.collider() }

    suspend fun look(solver: GpuSolver, step: Int) {
        if (every == 0 || step % every != 0) return
        val x = suspendCoroutine { waiting -> solver.read { waiting.resume(it) } }
        val cloth = 3 * example.model.vertexCount
        example.move(told, step)
        val behind = DoubleArray((x.size - cloth) / 3) { v ->
            sqrt((0 until 3).sumOf { (x[cloth + 3 * v + it] - told.next[3 * v + it]).let { d -> d * d } })
        }
        val letGo = suspendCoroutine { waiting -> solver.searched { waiting.resume(it.letGo) } }
        println(
            "EXAMPLE drawn after step $step: ${meetings.count(
                x,
            )} crossings, and ${meetings.count(x.copyOf(cloth) + told.next)} with the body as it " +
                "was told to go, which is at most ${1000 * behind.max()} mm on, over 1 mm at ${behind.count {
                    it > 0.001
                }} of ${behind.size} vertices, ${selves.count(x.copyOf(cloth))} of the crossings cloth with cloth, let go so far $letGo",
        )
    }
}

/**
 * Records time steps. Every so many of them, as `NEDO_RESIDUAL` says, it prints the length of the gradient of the
 * step energy, N, before each proposal, which would be zero if the step were solved exactly. It also says how far that is, as a
 * share of the length, from the gradient with the touching pairs sifted anew: no pair may be missing from those the last move was
 * sifted for.
 */
private class Residual(private val gpu: Gpu, example: Example) : AutoCloseable {
    private val every = setting("NEDO_RESIDUAL")?.toInt() ?: 0
    private val numbers = 3 * example.model.vertexCount
    private val proposals = example.plan.solver.iterations
    private val copies = gpu.buffer("gradients", 8L * numbers * proposals)
    private val places = gpu.buffer("places", 2L * 4 * numbers * proposals)

    /** How many proposals were recorded, those too that the GPU may leave out. */
    var recorded = 0
        private set

    suspend fun record(solver: GpuSolver, step: Int, encoder: GpuEncoder) {
        val watched = every > 0 && step % every == 0
        solver.step(encoder) {
            recorded++
            if (watched && it < proposals) {
                encoder.copy(solver.candidate, places, 8L * numbers, toOffset = 8L * numbers * it)
                encoder.copy(solver.optimizer.gradient, copies, 4L * numbers, toOffset = 4L * numbers * it)
                solver.evaluate(encoder)
                encoder.copy(solver.optimizer.gradient, copies, 4L * numbers, toOffset = 4L * numbers * (proposals + it))
            }
        }
        encoder.submit()
        if (!watched) return
        val all = suspendCoroutine { waiting -> gpu.read(copies, 2 * numbers * proposals) { waiting.resume(it) } }
        val lengths = (0 until proposals).map { p -> sqrt((0 until numbers).sumOf { all[p * numbers + it].toDouble().let { g -> g * g } }) }
        val apart = (0 until proposals).map { p ->
            sqrt((0 until numbers).sumOf { (all[p * numbers + it] - all[(proposals + p) * numbers + it]).toDouble().let { d -> d * d } }) /
                lengths[p]
        }
        println("EXAMPLE residual at step $step: ${lengths.joinToString(" ")}, sifted anew ${apart.joinToString(" ")} apart")
        val vertices = numbers / 3
        val passed = Points.unpack(suspendCoroutine { waiting -> gpu.readInts(places, 2 * numbers * proposals) { waiting.resume(it) } })
        val last = suspendCoroutine { waiting -> solver.read { waiting.resume(it) } }

        fun spread(what: String, length: (Int) -> Double) {
            val all = DoubleArray(vertices, length).also { it.sort() }
            println("EXAMPLE $what: " + listOf(0.5, 0.99, 0.999, 1.0).joinToString(" ") { all[((vertices - 1) * it).toInt()].toString() })
        }
        for (p in 0 until proposals) {
            fun way(v: Int, to: (Int) -> Double) = 1000 * sqrt((3 * v until 3 * v + 3).sumOf { (to(it) - passed[p * numbers + it]) pow 2 })
            spread("step $step before proposal $p, forces, mN") { v ->
                1000 * sqrt((3 * v until 3 * v + 3).sumOf { all[p * numbers + it].toDouble() pow 2 })
            }
            spread("step $step proposal $p moves, mm") { v ->
                way(v) {
                    if (p + 1 <
                        proposals
                    ) {
                        passed[(p + 1) * numbers + it]
                    } else {
                        last[it]
                    }
                }
            }
            spread("step $step before proposal $p from the end, mm") { v -> way(v) { last[it] } }
        }
    }

    private infix fun Double.pow(power: Int): Double = (1..power).fold(1.0) { product, _ -> product * this }

    override fun close() {
        copies.close()
        places.close()
    }
}

/** An example scene with its cloth's vertices in the order the reference puts them in. */
private class Example(val plan: ExamplePlan) {
    private val garment = Npz.read(plan.folder + "/garment.npz")
    private val body = Npz.read(plan.folder + "/body.npz")
    private val order = MeshOrder.of(garment.getValue("rest").doubles(), garment.getValue("triangles").whole())
    val motion = Motion(checkNotNull(body.getValue("vertices").floats), body.getValue("timestamps").doubles())
    val model = ClothModel.ofRestMesh(order.arrange(garment.getValue("rest").doubles()), order.faces, plan.material)
    val start = order.arrange(garment.getValue("cloth_positions").doubles())
    val velocity = order.arrange(garment.getValue("cloth_velocities").doubles())
    val steps = floor(motion.length / plan.physics.dt + ROUNDING).toInt()

    init {
        val sewn = garment["stitch_indices"]?.let { it.shape.first() > 0 } == true
        check(!sewn) { "sewn scenes are not run yet" }
    }

    fun collider(): Collider = Collider(motion.at(0.0), body.getValue("body_triangles").whole())

    /** The body as the solver has it. */
    val carried: Collider by lazy { collider() }

    /** Moves the body as it goes during [step], counted from one. */
    fun move(collider: Collider, step: Int) = collider.moveTo(motion.at(time(step - 1)), motion.at(time(step)))

    /** When [step], counted from one, has been taken, s. */
    fun time(step: Int): Double = step * plan.physics.dt

    /** The cloth of [positions] in the scene's own order. */
    fun restore(positions: DoubleArray): FloatArray =
        order.restore(positions.copyOf(3 * model.vertexCount)).let { all -> FloatArray(all.size) { all[it].toFloat() } }

    /** What [cloth], in the scene's own order, looks like after [step], in numbers that do not depend on which way a fold falls. */
    fun shape(cloth: FloatArray, step: Int): String {
        val x = DoubleArray(cloth.size) { cloth[it].toDouble() }
        val count = x.size / 3
        val middle = (0 until 3).map { axis -> (0 until count).sumOf { x[3 * it + axis] } / count * MILLIMETRES }
        val collider = collider().also { it.moveTo(motion.at(time(step))) }
        val planes = BodyPlanes(count, collider.parts).also { collider.planes(x, it, DEEPEST) }
        val nearest = (0 until count * collider.parts).minOf { at ->
            val v = at / collider.parts
            (0 until 3).sumOf { (x[3 * v + it] - planes.points[3 * at + it]) * planes.normals[3 * at + it] }
        }
        val rest = garment.getValue("rest").doubles()
        val faces = garment.getValue("triangles").whole()
        val stretches = DoubleArray(faces.size) {
            val (a, b) = faces[it] to faces[if (it % 3 == 2) it - 2 else it + 1]
            length(x, a, b) / length(rest, a, b)
        }.also { it.sort() }
        return "middle at ${middle.joinToString(" ")} mm, lowest ${(0 until count).minOf { x[3 * it + 1] } * MILLIMETRES} mm, " +
            "nearest the body ${nearest * MILLIMETRES} mm, stretched ${stretches[(MOST * stretches.lastIndex).toInt()]} and ${stretches.last()} times"
    }

    private fun length(x: DoubleArray, a: Int, b: Int): Double = sqrt(
        (0 until 3).sumOf {
            (x[3 * a + it] - x[3 * b + it]).let { d -> d * d }
        },
    )

    override fun toString() = "${model.vertexCount} cloth vertices, ${model.topology.faceCount} triangles, " +
        "a time step of ${plan.physics.dt} s and ${plan.solver.iterations} proposals"

    private companion object {
        const val ROUNDING = 1e-7
        const val MILLIMETRES = 1e3

        /** How far inside the body a vertex is still found to be in it, m. */
        const val DEEPEST = 0.05

        /** The share of the edges that is stretched no more than the first number for it says. */
        const val MOST = 0.99
    }
}

/** A scene's settings as the reference reads them: its base settings file with the scene's own on top. */
private class ExamplePlan(private val values: Map<String, String>, val folder: String) {
    private fun number(name: String, otherwise: Double): Double = values[name]?.toDoubleOrNull() ?: otherwise

    val material = ClothMaterial(
        number("material.density", DENSITY),
        number("material.tri_ke", SHEAR),
        number("material.tri_ka", AREA),
        number("material.edge_ke", BEND),
    )
    val physics = Physics().let { usual ->
        val friction = number("material.friction", usual.bodyFriction)
        usual.copy(
            dt = setting("NEDO_RATE")?.toDouble()?.let { 1 / it } ?: number("physics.dt", usual.dt),
            gravity = number("physics.gravity", usual.gravity),
            dampingRate = number("physics.damping_rate", usual.dampingRate),
            bodyContactRadius = number("physics.body_contact_radius", usual.bodyContactRadius),
            bodyContactStiffness = number("physics.body_contact_stiffness", usual.bodyContactStiffness),
            clothContactRadius = number("physics.cloth_contact_radius", usual.clothContactRadius),
            clothContactStiffness = number("physics.cloth_contact_stiffness", usual.clothContactStiffness),
            bodyFriction = friction,
            clothFriction = number("material.cloth_friction", friction),
            frictionSpeed = number("physics.friction_eps", usual.frictionSpeed),
            edgeEpsilon = number("solver.edge_eps", usual.edgeEpsilon),
        )
    }
    val solver = SolverSettings().let { usual ->
        check(values["solver.dat"] == "true") { "the scene runs without truncation, which is not run here" }
        check("body_motion" !in values && "body_motion.mode" !in values) { "the scene's body moves with the cloth, which is not run here" }
        usual.copy(
            iterations = setting("NEDO_ITERATIONS")?.toInt() ?: number("solver.iterations", usual.iterations.toDouble()).toInt(),
            // The reference makes no more proposals after a fast hit, and these scenes are compared with it.
            hitIterations = setting("NEDO_HIT_ITERATIONS")?.toInt() ?: 0,
            coarse = setting("NEDO_COARSE")?.toInt() ?: 0,
            queryRadius = number("solver.query_radius", usual.queryRadius),
            filterRings = number("solver.filter_rings", usual.filterRings.toDouble()).toInt(),
            gamma = number("solver.dat_gamma", usual.gamma),
            reuseContacts = values["solver.reuse_contacts"] == "true",
            bodyAsPlanes = setting("NEDO_PLANES") != "off",
            start = Start.valueOf((values["solver.initialization"] ?: "adaptive").uppercase()),
        ).let { theirs ->
            if (setting("NEDO_DEFAULTS") == null) {
                theirs
            } else {
                SolverSettings(
                    iterations = theirs.iterations,
                    hitIterations = setting("NEDO_HIT_ITERATIONS")?.toInt() ?: usual.hitIterations,
                    coarse = theirs.coarse,
                    queryRadius = setting("NEDO_QUERY")?.toDouble()?.div(1000.0) ?: usual.queryRadius,
                    reuseContacts = setting("NEDO_REUSE")?.let { it == "1" } ?: usual.reuseContacts,
                )
            }
        }
    }
    val saveStride = setting("NEDO_STRIDE")?.toInt() ?: number("save_stride", 1.0).toInt()

    companion object {
        const val DENSITY = 0.2
        const val SHEAR = 10.0
        const val AREA = 20.0
        const val BEND = 1e-3

        fun read(path: String): ExamplePlan {
            val own = values(path)
            val folder = path.substringBeforeLast('/', ".")
            val base = own["base_config"]?.let { values("$folder/$it") }.orEmpty()
            return ExamplePlan(base + own, "$folder/${own.getValue("sequence")}")
        }

        /** The file's `section:` and `key: value` lines as `section.key` to value. */
        private fun values(path: String): Map<String, String> {
            val values = LinkedHashMap<String, String>()
            var section = ""
            for (line in bytesOf(path).decodeToString().lines()) {
                val text = line.substringBefore('#').trimEnd()
                if (':' !in text) continue
                val name = text.substringBefore(':').trim()
                val value = text.substringAfter(':').trim()
                if (!text.startsWith(' ')) section = if (value.isEmpty()) "$name." else ""
                if (value.isNotEmpty()) values[(if (text.startsWith(' ')) section else "") + name] = value
            }
            return values
        }
    }
}
