package com.isycat.nedo.gpu

/**
 * What the pairs of primitives the last search listed do to the cloth: they push each other apart where they touch
 * and friction holds them (push.wgsl), and no move may take one through the other (divide.wgsl).
 *
 * Before either, the few pairs that can matter are sifted from the lists. See [GpuNear].
 *
 * What each touching pair has given to friction is kept from one step to the next in a table (holds.wgsl), which
 * pairs find their place in by their own numbers, since every search lists them anew. There are two tables: the end
 * of a step fills the one that the step did not read, so what pairs had given a step earlier is still there to
 * judge rest by. [grow] makes the tables larger, at O(places).
 *
 * @param near sifts the pairs, and is closed with this.
 * @param origin where it was when the step began, which friction measures sliding from.
 * @param before where it was when the last step began, which friction is measured from when rest is judged.
 * @param wanted where each vertex is wanted to go.
 * @param into three numbers per cloth vertex, which the forces are added to: the gradient, or if they are [early] what
 * [GpuElastic.pushed] says.
 * @param places how many places each table of what pairs have given has to begin with: a power of two.
 */
internal class GpuPairs(
    private val make: Passes,
    private val search: GpuSearch,
    private val near: GpuNear,
    private val origin: GpuBuffer,
    private val before: GpuBuffer,
    private val wanted: GpuBuffer,
    private val into: GpuBuffer,
    val early: Boolean,
    places: Int,
) : AutoCloseable {
    private val gpu = make.gpu

    /** How many places each table has. */
    var places: Int = places
        private set

    /** For each vertex, the bits of the share of its way it may go in the move being worked out. */
    val shares: GpuBuffer = gpu.buffer("shares", 4L * search.mesh.vertexCount)

    /** Where the pushes are added up in whole numbers although they are not [early], and the pass that then adds them [into] the gradient. */
    private val late: GpuBuffer? = if (make.exact && !early) gpu.buffer("late pushes", into.bytes / FORCE * PUSH) else null
    private val settle = late?.let {
        val code = Shaders.STEP_OF_PUSH + Shaders.TAKE_PUSHES + Shaders.SETTLE
        make.pass(code, "settle", (into.bytes / FORCE).toInt(), "ww", it, into)
    }
    private var tables = tables(places)

    /** Which table holds what pairs had given when the step being recorded began. */
    private var now = 0

    /** Whether either table may hold anything. */
    private var filled = false
    private var passes = Over()

    init {
        gpu.write(shares, IntArray(search.mesh.vertexCount) { 1f.toRawBits() })
    }

    /** Two empty tables of [places] places. */
    private fun tables(places: Int): List<GpuBuffer> {
        val empty = IntArray(HOLD_HEAD + HOLD * places) { if (it >= HOLD_HEAD && (it - HOLD_HEAD) % HOLD == 0) NO_HOLD else 0 }
        return List(2) { gpu.buffer("held by pairs", 4L * empty.size).also { table -> gpu.write(table, empty) } }
    }

    /** The passes over the lists of pairs and the tables as they are now. */
    private inner class Over {
        private val emptying = Shaders.HOLDS + Shaders.FORGET

        /** What [divide] records, and what it records of a move that is made only if the one before it asked for a search. */
        val divide = dividing(again = false)
        val divideAgain = dividing(again = true)
        val lay = near.laying(origin)
        val layAtRest = near.laying(before)
        val laySpots = near.layingSpots(origin)
        private val sifting = near.touching()
        private val adding = when {
            early || late != null -> Shaders.STEP_OF_PUSH + Shaders.SUM_IN_STEPS
            make.addsFloats -> Shaders.SUM
            else -> Shaders.SUM_BY_EXCHANGE
        }
        val push = tables.map { sifting + touching(adding + Shaders.PUSH, "push", it, late ?: into) }

        /** As [push], for the pairs the last move was sifted for. */
        val pushSifted = tables.map { touching(adding + Shaders.PUSH, "push", it, late ?: into, ofMove = true) }
        val keep = tables.indices.map {
            if (near.sharing) {
                listOf(laySpots, touching(Shaders.PUT + Shaders.KEEP, "keep", tables[it], tables[1 - it], ofMove = true))
            } else {
                listOf(lay) + sifting + touching(Shaders.PUT + Shaders.KEEP, "keep", tables[it], tables[1 - it])
            }
        }

        /** As [keep], for a step that has ended: what it slid from is by then where the mesh was a step ago. */
        val keepAgain =
            tables.indices.map { listOf(layAtRest) + sifting + touching(Shaders.PUT + Shaders.KEEP, "keep", tables[it], tables[1 - it]) }
        val forget = listOf("forget", "forget_for_step").map { entry ->
            tables.indices.map { make.pass(emptying, entry, places, "wrr", tables[it], search.control, tables[1 - it]) }
        }

        private fun dividing(again: Boolean) = near.moving(wanted, again) + near.overPairs(
            Shaders.CLOSEST + Shaders.SEPARATE + Shaders.DIVIDE, "divide_near", "rrrrrw", again,
            search.spots, near.moves, search.net, search.control, near.pairs, shares,
        )

        /** The pass over the pairs sifted to touch, or [ofMove] for the last move, that reads the table [read] and writes [written]. */
        private fun touching(code: String, entry: String, read: GpuBuffer, written: GpuBuffer, ofMove: Boolean = false) = near.overPairs(
            "const SIFTED: u32 = ${if (ofMove) "CONTROL_MOVE" else "CONTROL_TOUCH"};\n" +
                Shaders.CLOSEST + Shaders.FRICTION + Shaders.HOLDS +
                Shaders.TOUCH +
                code,
            entry, "rrrrrrw", false,
            search.spots, near.moves, search.net, search.control, near.pairs, read, written,
        )
    }

    /**
     * Records the vertices being laid out where they are, for [GpuElastic] and [push], with the way each has gone since
     * the step began, or [atRest] since the last step did, as rest is judged. [moved] is for right after a move, as in [push].
     */
    fun lay(encoder: GpuEncoder, atRest: Boolean = false, moved: Boolean = false): Unit = when {
        moved -> passes.laySpots
        atRest -> passes.layAtRest
        else -> passes.lay
    }.run(encoder)

    /**
     * Records the pairs' forces being added to the gradient, once [lay] has laid out the vertices, with [atRest] and
     * [moved] as it was told. Right after a move and with [GpuNear.sharing], the pairs it was sifted for are all that may touch.
     */
    fun push(encoder: GpuEncoder, atRest: Boolean = false, moved: Boolean = false) {
        if (moved) passes.pushSifted[now].run(encoder) else passes.push[if (atRest) 1 - now else now].forEach { it.run(encoder) }
        settle?.run(encoder)
    }

    /** Records what each pair has given by the end of the step being carried over to the next. */
    fun keep(encoder: GpuEncoder) {
        passes.forget[1][1 - now].run(encoder)
        passes.keep[now].forEach { it.run(encoder) }
        now = 1 - now
        filled = true
    }

    /** Records every pair forgetting what it has given, as when friction stops holding. */
    fun forget(encoder: GpuEncoder) {
        if (filled) passes.forget[0].forEach { it.run(encoder) }
        filled = false
    }

    /**
     * Reads, as the last step recorded left them, how many pairs have found no room in a table since the tables
     * were last made larger, and how many the table holds something for.
     */
    fun held(done: (lost: Int, holding: Int) -> Unit): Unit = gpu.readInts(tables[now], HOLD_HEAD) { done(it[0], it[1]) }

    /**
     * Takes back the last [steps] steps recorded, which met a list with no room and so kept nothing, and makes the
     * passes anew on the lists of pairs as the search has them now.
     */
    fun retake(steps: Int) {
        if (steps % 2 == 1) now = 1 - now
        near.fit()
        passes = Over()
    }

    /**
     * Makes the tables large enough that [pairs] pairs fill a quarter of them, and moves what they hold over.
     *
     * @param again whether the last step ended with pairs that found no room, and nothing has been recorded since:
     * what its pairs keep is then worked out again, so that none is lost.
     * @return why there can be no such tables, or null when there now are.
     */
    fun grow(pairs: Int, again: Boolean): String? {
        val larger = generateSequence(places) { 2 * it }.first { it >= FILL * pairs.toLong() }
        val bytes = 4L * (HOLD_HEAD + HOLD.toLong() * larger)
        if (bytes > gpu.largestBuffer) {
            return "$pairs touching pairs need a table of $bytes bytes to remember what friction holds, " +
                "and this GPU's largest is ${gpu.largestBuffer}"
        }
        resize(larger, again)
        return null
    }

    /** Gives the tables [larger] places, a power of two, and moves what they hold over. See [grow] for [again]. */
    fun resize(larger: Int, again: Boolean) {
        val old = tables
        val smaller = places
        tables = tables(larger)
        places = larger
        val encoder = gpu.encoder()
        for (table in old.indices) {
            // The table of a step that lost pairs is filled again from the one before it, not moved over.
            if (again && table == now) continue
            make.pass(Shaders.HOLDS + Shaders.PUT + Shaders.REHASH, "rehash", smaller, "rw", old[table], tables[table]).run(encoder)
        }
        passes = Over()
        if (again) passes.keepAgain[1 - now].forEach { it.run(encoder) }
        encoder.submit()
        old.forEach { it.close() }
    }

    /**
     * Records the share of its way each vertex may go being lowered to what its pairs allow.
     *
     * @param again whether this is to happen only if the move before it asked for a search.
     */
    fun divide(encoder: GpuEncoder, again: Boolean = false) {
        if (again) passes.divideAgain.forEach { it.run(encoder) } else passes.divide.forEach { it.run(encoder) }
    }

    override fun close(): Unit = (tables + shares + near + listOfNotNull(late)).forEach { it.close() }

    companion object {
        /** Tables are made larger when more than one place in this many is taken, and are then a quarter full. */
        const val FULLEST = 2
        private const val FILL = 4

        /** Bytes a vertex takes in the gradient, and in the sum of its pushes in whole numbers. See sum_in_steps.wgsl. */
        private const val FORCE = 12L
        const val PUSH = 24L

        /** Numbers per place of a table and in front of the places, and the first number of a free place. See holds.wgsl. */
        private const val HOLD = 5
        private const val HOLD_HEAD = 2
        private const val NO_HOLD = -1
    }
}
