package com.isycat.nedo.gpu

import com.isycat.nedo.sim.ClothModel

/**
 * The gradient of the step energy on the GPU, but for the push between pairs: inertia, gravity and the push of the
 * [body] at every vertex, and the membrane, bending, stitches and stays of [model]. The same energies as
 * [com.isycat.nedo.sim.ClothEnergy], in 32-bit floats.
 *
 * As in the NeDO reference one pass writes what each vertex has by itself, and one over triangles and hinges adds their
 * pulls to it atomically, in an order that differs from run to run, and with it the last bits of the sums. On a GPU that
 * cannot add floats atomically the pulls are written down first, and the pass over vertices adds them up. Stitches and stays, which the
 * reference has none of, are a pass each where there are any. One evaluation costs O(V + F + H + S): a group of stays
 * adds up its own vertices only, shared out among a workgroup's invocations.
 *
 * @param positions where the gradient is taken.
 * @param near has laid out the same positions and how far they have moved: see [GpuPairs.lay].
 * @param inertial where each cloth vertex would go by its velocity alone.
 * @param origin where the cloth was when the step began.
 * @param gradient where the gradient is written, three numbers per cloth vertex.
 */
internal class GpuElastic(
    private val make: Passes,
    model: ClothModel,
    positions: GpuBuffer,
    near: GpuNear,
    inertial: GpuBuffer,
    origin: GpuBuffer,
    body: GpuBody?,
    gradient: GpuBuffer,
) : AutoCloseable {
    private val gpu = make.gpu
    private val topology = model.topology
    private val stitches = model.stitches

    /** The vertices of all triangles, then of all hinges, and in the same order what each is like at rest. */
    private val elements = ints("triangles and hinges", topology.faces + topology.hinges)
    private val elementRest = floats("rest shapes", FACE_REST * topology.faceCount + 2 * topology.hingeCount) {
        val f = it / FACE_REST
        val hinge = it - FACE_REST * topology.faceCount
        if (hinge >= 0) return@floats if (hinge % 2 == 0) model.hingeWeight[hinge / 2] else model.hingeRestAngle[hinge / 2]
        when (val part = it % FACE_REST) {
            REST_AREA -> model.faceArea[f]
            REST_SHEAR -> model.faceShear[f]
            REST_BULK -> model.faceBulk[f]
            else -> model.restInverse[4 * f + part]
        }
    }
    private val stitchEnds = ints("stitches", stitches.indices)
    private val stitchRest = floats("stitch rest shapes", 2 * stitches.count) {
        if (it % 2 == 0) stitches.ratio[it / 2] else stitches.rest[it / 2]
    }
    private val held = model.stays

    // Per vertex its axis, height, weight and group, then per group the hardest it is pulled and its reach, and
    // last a place for each group's pull, which the GPU works out.
    private val stays = floats("stays", STAY * held.count + 3 * held.groups) {
        val v = it / STAY
        val g = (it - STAY * held.count) / 2
        when {
            g >= held.groups -> 0.0
            v >= held.count -> if ((it - STAY * held.count) % 2 == 0) held.limit[g] else held.reach[g]
            it % STAY == STAY_HEIGHT -> held.height[v]
            it % STAY == STAY_WEIGHT -> held.weight[v]
            it % STAY == STAY_GROUP -> held.group[v].toDouble()
            else -> held.axis[3 * v + it % STAY]
        }
    }

    // Where each group's vertices start in the list that follows, one more than there are groups, then that list.
    private val stayMembers: GpuBuffer

    /** What the pass over vertices reads of the body where there is none. */
    private val nothing = gpu.buffer("no body", 32L)

    /** The mass of every vertex, and where the pulls on corners are written down first, those too: see gather.wgsl. */
    private val mass: GpuBuffer = if (make.addsFloats) {
        floats("mass", model.vertexCount) { model.mass[it] }
    } else {
        corners(topology.faces + topology.hinges + stitches.indices, model.mass)
    }

    /**
     * Where the pushes between pairs are added up in whole numbers before [evaluate], which adds them to the gradient, or null
     * where they are added to it after. See sum_in_steps.wgsl.
     */
    val pushed: GpuBuffer? =
        if (!make.addsFloats && gpu.buffersAtOnce >= TO_TAKE_PUSHES) gpu.buffer("pushes", GpuPairs.PUSH * model.vertexCount) else null
    private val stay: Pass
    private val alone: Pass
    private val aloneAtRest: Pass

    /** As [alone], and lays the vertices out on the way. */
    private val aloneLaying: Pass?

    /** Whether [evaluateLaying] can be recorded. */
    val lays: Boolean get() = aloneLaying != null
    private val pulls: List<Pass>

    /** Which vertices are led, a bit each, and [pulls] without what pulls only on those, or null while none is. */
    private val led = gpu.buffer("led", 4L * groups(model.vertexCount, Int.SIZE_BITS))
    private var pullsOnSolved: List<Pass>? = null
    private val withLed: Lazy<List<Pass>>

    init {
        val first = IntArray(held.groups + 1)
        for (v in 0 until held.count) first[held.group[v] + 1]++
        for (g in 0 until held.groups) first[g + 1] += first[g]
        val place = first.copyOf()
        val members = IntArray(held.count)
        for (v in 0 until held.count) members[place[held.group[v]]++] = v
        stayMembers = ints("stay members", first + members)
        stay = make.shared(Shaders.STAY, "stay", held.groups, "rwr", positions, stays, stayMembers)
        val pushing = partsNamed(body?.parts ?: 0) + Shaders.FRICTION +
            (if (make.addsFloats) Shaders.OWN_MASS else Shaders.GATHER) +
            (if (pushed == null) Shaders.PUSH_LATER else Shaders.STEP_OF_PUSH + Shaders.PUSHED + Shaders.TAKE_PUSHES) + Shaders.ALONE
        val planes = body?.planes ?: nothing
        fun alone(held: GpuBuffer?) = if (pushed == null) {
            make.pass(
                pushing + Shaders.LAID, "alone", model.vertexCount, "rrrrrrrw",
                positions, inertial, mass, stays, near.moves, planes, held ?: nothing, gradient,
            )
        } else {
            make.pass(
                pushing + Shaders.LAID, "alone", model.vertexCount, "rrrrrrrww",
                positions, inertial, mass, stays, near.moves, planes, held ?: nothing, gradient, pushed,
            )
        }
        alone = alone(body?.held)
        aloneAtRest = alone(body?.heldBefore)
        aloneLaying = if (make.addsFloats && gpu.buffersAtOnce >= TO_LAY && near.points == model.vertexCount) {
            make.pass(
                Shaders.SPOTS + pushing + Shaders.LAY_NOW, "alone", model.vertexCount, "rrrrwrrwrw",
                positions, inertial, mass, stays, near.moves, planes, body?.held ?: nothing, gradient, origin, near.spots,
            )
        } else {
            null
        }
        val give = if (make.addsFloats) Shaders.SUM + Shaders.GIVE_NOW else Shaders.GIVE_LATER
        val into = if (make.addsFloats) gradient else mass
        pulls = listOf(
            make.pass(
                Shaders.SPOTS + give + Shaders.NONE_LED + Shaders.ELASTIC,
                "elastic",
                topology.faceCount + topology.hingeCount,
                "rrrw",
                near.spots,
                elements,
                elementRest,
                into,
            ),
            make.pass(give + Shaders.STITCH, "stitch", stitches.count, "rrrw", positions, stitchEnds, stitchRest, into),
        )
        withLed = lazy {
            val code = Shaders.SPOTS + give + Shaders.LED + Shaders.ELASTIC
            val count = topology.faceCount + topology.hingeCount
            listOf(make.pass(code, "elastic", count, "rrrwr", near.spots, elements, elementRest, into, led)) + pulls.drop(1)
        }
    }

    /** Sets which vertices are [led], or that none is. Where pulls are written down first, those left out keep what they were. */
    fun lead(led: BooleanArray?) {
        if (led == null) {
            pullsOnSolved = null
            return
        }
        gpu.write(
            this.led,
            IntArray(groups(led.size, Int.SIZE_BITS)) { at ->
                (0 until Int.SIZE_BITS).fold(0) { bits, n -> bits or (if (led.getOrElse(Int.SIZE_BITS * at + n) { true }) 1 shl n else 0) }
            },
        )
        pullsOnSolved = withLed.value
    }

    /**
     * Records one evaluation of the gradient, whose positions have been laid out. With [atRest] friction on the body goes
     * on from what it had given when the last step began, as those positions have to have been laid out for. With [solvedOnly] the
     * gradient of vertices that are led means nothing.
     */
    fun evaluate(encoder: GpuEncoder, atRest: Boolean = false, solvedOnly: Boolean = false) {
        stay.run(encoder)
        val own = if (atRest) aloneAtRest else alone
        val pulls = pullsOnSolved?.takeIf { solvedOnly } ?: pulls
        for (pass in if (make.addsFloats) listOf(own) + pulls else pulls + own) pass.run(encoder)
    }

    /** As [evaluate] with `solvedOnly`, for positions that have not been laid out: that is done on the way. */
    fun evaluateLaying(encoder: GpuEncoder) {
        stay.run(encoder)
        checkNotNull(aloneLaying).run(encoder)
        for (pass in pullsOnSolved ?: pulls) pass.run(encoder)
    }

    override fun close() {
        listOf(elements, elementRest, stitchEnds, stitchRest, mass, stays, stayMembers, nothing, led, pushed).forEach { it?.close() }
    }

    /**
     * Room for the pull on each corner of a triangle, a hinge or a stitch, whose vertex [owner] names, and behind it what
     * gather.wgsl reads: the [mass] of every vertex, and which corners belong to it.
     */
    private fun corners(owner: IntArray, mass: DoubleArray): GpuBuffer {
        val first = IntArray(mass.size + 1)
        for (vertex in owner) first[vertex + 1]++
        for (v in mass.indices) first[v + 1] += first[v]
        val next = first.copyOf()
        val list = IntArray(owner.size)
        for (corner in owner.indices) list[next[owner[corner]]++] = corner
        val masses = IntArray(mass.size) { mass[it].toFloat().toRawBits() }
        val pulls = 12L * owner.size
        return gpu.buffer("corner forces", pulls + 4L * (masses.size + first.size + list.size)).also {
            gpu.write(it, masses + first + list, offset = pulls)
        }
    }

    /** A buffer of whole numbers. An empty list still gets a buffer, which a program then never reads. */
    private fun ints(label: String, values: IntArray): GpuBuffer {
        val buffer = gpu.buffer(label, 4L * maxOf(values.size, 1))
        gpu.write(buffer, values)
        return buffer
    }

    private fun floats(label: String, count: Int, value: (Int) -> Double): GpuBuffer {
        val buffer = gpu.buffer(label, 4L * maxOf(count, 1))
        gpu.write(buffer, FloatArray(count) { value(it).toFloat() })
        return buffer
    }

    private companion object {
        /** The buffers that alone.wgsl uses with lay_now.wgsl. */
        const val TO_LAY = 10

        /** And with pushed.wgsl. */
        const val TO_TAKE_PUSHES = 9

        /** Numbers per triangle in its rest shape: four of the inverse rest matrix, then these. */
        const val FACE_REST = 7
        const val REST_AREA = 4
        const val REST_SHEAR = 5
        const val REST_BULK = 6

        /** Numbers per vertex in its stay: the three of its axis, then these. */
        const val STAY = 6
        const val STAY_HEIGHT = 3
        const val STAY_WEIGHT = 4
        const val STAY_GROUP = 5
    }
}
