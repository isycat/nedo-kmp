package com.isycat.nedo.gpu

/**
 * One number every program can read. A whole number unless [real].
 *
 * Sizes come first, so that one compiled program serves cloth of any size: cloth that is cut again gets new
 * buffers and keeps its programs.
 */
internal enum class SceneValue(val real: Boolean = false) {
    /** How many vertices the cloth has. */
    CLOTH,

    /** How many vertices the cloth and the body have together. Cloth comes first. */
    POINTS,

    /** How many triangles the cloth has. */
    FACES,
    HINGES,
    STITCHES,

    /** How many groups the cloth's vertices are stayed in. Zero when nothing is stayed. */
    STAY_GROUPS,

    /** How many cloth vertices each invocation of describe.wgsl looks at. */
    RUN,

    /** How many triangles the cloth and the body have together. Cloth comes first. */
    ALL_FACES,

    /** How many edges the cloth has. */
    EDGES,

    /** How many edges the cloth and the body have together. Cloth comes first. */
    ALL_EDGES,

    /** Not zero when cloth collides with cloth. */
    SELF_CONTACT,

    /** The grids that contacts are searched in have two to this power cells along each axis. */
    CELLS_LOG,

    /** How many pairs with boxes near each other each of the two lists of those has room for. */
    CANDIDATE_ROOM,

    /** How many pairs each of the two lists of pairs has room for. */
    PAIR_ROOM,

    /** How many workgroups take turns at the pairs that are sifted. See sift.wgsl. */
    STRIDERS,

    /** The most vertices that a search for only a few is for. See few.wgsl. */
    MOST_FEW,

    /** Where a step's first guess starts: 0 where velocity takes the cloth, 1 adaptive, 2 in free fall. */
    START,

    /** The time step, s. */
    DT(real = true),

    /** The furthest that a vertex of a body that the solve carries may go in one move, m. */
    BODY_MOVE(real = true),

    /** m/s², along -y. */
    GRAVITY(real = true),

    /** The share of its velocity cloth keeps from one step to the next. */
    KEEP(real = true),

    /** N/m. */
    STITCH_STIFFNESS(real = true),

    /** The hardest a stitch pulls, N. */
    STITCH_LIMIT(real = true),

    /** The logarithm of [REACH]: the optimizer's step scale is held to it. */
    LOG_REACH(real = true),

    /** How far a vertex may go from where contacts were last searched, m. */
    REACH(real = true),

    /** The distance from the body at which cloth starts to be pushed away, m. */
    BODY_RADIUS(real = true),

    /** N/m. */
    BODY_STIFFNESS(real = true),

    /** The friction coefficient of cloth on the body. */
    BODY_FRICTION(real = true),

    /** The distance a contact slides in one step below which friction fades to zero, m. */
    SLIDE(real = true),

    /** The distance within which a cloth vertex looks for the body, m. */
    PLANE_REACH(real = true),

    /** The distance within which primitives are listed as possible contacts, m. */
    QUERY(real = true),

    /** How many of the steps that spots.wgsl counts positions in make a metre. */
    SPOTS(real = true),

    /** One of those steps, m. Exact, since they are a power of two to the metre. */
    SPOT(real = true),

    /** The largest extent along an axis at which a triangle, and an edge, of the cloth counts as small. See cells.wgsl. */
    FACE_SMALL(real = true),
    EDGE_SMALL(real = true),

    /** The same for the body's. */
    BODY_FACE_SMALL(real = true),
    BODY_EDGE_SMALL(real = true),

    /** The widths of the cells that the cloth's small triangles and edges, the body's, and all large ones are sorted into, m. */
    FACE_CELL(real = true),
    EDGE_CELL(real = true),
    BODY_FACE_CELL(real = true),
    BODY_EDGE_CELL(real = true),
    LARGE_FACE_CELL(real = true),
    LARGE_EDGE_CELL(real = true),

    /** The distance between two pieces of cloth at which they start to push apart, m. */
    CLOTH_RADIUS(real = true),

    /** How stiffly two pieces of cloth push apart, N/m. */
    CLOTH_STIFFNESS(real = true),

    /** The friction coefficient of cloth on cloth. */
    CLOTH_FRICTION(real = true),

    /** How stiffly the cloth's and the body's triangles and edges push apart, N/m, on top of the body's own push. */
    PAIR_STIFFNESS(real = true),

    /** The squared length below which an edge counts as a point when two edges are measured, m². */
    EDGE_POINT(real = true),

    /** The share of the way to a dividing plane a vertex may go in one move. */
    GAMMA(real = true),
}

/** The numbers of [SceneValue] for one scene, as the uniform buffer every program binds first. */
internal class Scene(private val gpu: Gpu) : AutoCloseable {
    val buffer: GpuBuffer = gpu.buffer("scene", 4L * SceneValue.entries.size, uniform = true)
    private val bits = IntArray(SceneValue.entries.size)

    operator fun set(value: SceneValue, number: Int) {
        require(!value.real) { "$value is not a whole number" }
        bits[value.ordinal] = number
    }

    operator fun set(value: SceneValue, number: Double) {
        require(value.real) { "$value is a whole number" }
        // A 32-bit float has no room for more, and WGSL no infinity.
        bits[value.ordinal] = number.coerceIn(-Float.MAX_VALUE.toDouble(), Float.MAX_VALUE.toDouble()).toFloat().toRawBits()
    }

    /** Sends the numbers to the GPU. Work submitted from now on reads them. */
    fun write(): Unit = gpu.write(buffer, bits)

    override fun close(): Unit = buffer.close()

    companion object {
        /** The uniform as WGSL: a program that starts with this reads `scene.cloth`, `scene.dt` and so on. */
        val WGSL: String = SceneValue.entries.joinToString(
            "",
            "struct Scene {\n",
            "}\n@group(0) @binding(0) var<uniform> scene: Scene;\n",
        ) {
            "    ${it.name.lowercase()}: ${if (it.real) "f32" else "u32"},\n"
        }
    }
}

/** What can be recorded any number of times. */
internal interface Recorded {
    fun run(encoder: GpuEncoder)
}

/** One compute program on its buffers. */
internal class Pass(
    private val program: GpuProgram,
    private val bindings: GpuBindings,
    private val groups: Int,
    private val rows: Int = 1,
) : Recorded {
    override fun run(encoder: GpuEncoder): Unit = encoder.run(program, bindings, groups, rows)
}

/**
 * How many workgroups the passes of each kind get, as the GPU decides: three numbers a kind in [buffer], along x, y
 * and z. [most] says how many of them a kind can have at the time of asking.
 */
internal class Allowed(val buffer: GpuBuffer, val most: (kind: Int) -> Int)

/** A compute program on its buffers whose workgroups the GPU decides about. */
internal class CountedPass(
    private val program: GpuProgram,
    private val bindings: GpuBindings,
    private val allowed: Allowed,
    private val kind: Int,
    private val itself: Boolean,
) : Recorded {
    override fun run(encoder: GpuEncoder) {
        if (itself) return encoder.run(program, bindings, allowed.buffer, Passes.COUNTS * Int.SIZE_BYTES * kind.toLong())
        val most = allowed.most(kind)
        encoder.run(program, bindings, minOf(most, Passes.ROW), groups(most, Passes.ROW))
    }
}

/** How scan.wgsl adds counts up. */
internal object Scan {
    /** Counts a workgroup adds up. */
    const val BLOCK = 4096

    /** Bytes for where the lists of [counts] counts start, and for the sums of their blocks. */
    fun startsBytes(counts: Int): Long = 4L * (counts + 4)

    fun sumsBytes(counts: Int): Long = 4L * groups(counts, BLOCK)
}

/**
 * A number of the scene's that a program has as a constant. Programs that are made ahead of time take it when they are
 * loaded, so it may not be used where WGSL has to know it: as the length of an array, or in another constant.
 */
internal fun given(name: String, number: Int): String = "const $name: u32 = ${number}u;$GIVEN\n"

/** What tells a constant of [given]. */
internal const val GIVEN: String = " // given"

/** How many parts a body has, as the constant PARTS. Only programs for a body of several take it when they are loaded. */
internal fun partsNamed(parts: Int): String = if (parts > 1) given("PARTS", parts) else "const PARTS: u32 = ${parts}u;\n"

/** What a program that takes places in lists starts with: see team.wgsl. */
internal fun Gpu.teamwork(): String = lane() + if (team > 0) "const TEAM: u32 = ${team}u;\n" + Shaders.TEAM else Shaders.NO_TEAM

/** What an invocation is told of its place in the workgroup and, where there are teams, of its team and its place there. */
internal fun Gpu.lane(): String = "struct Lane {\n    @builtin(local_invocation_index) index: u32,\n" +
    (if (team > 0) "    @builtin(subgroup_invocation_id) number: u32,\n    @builtin(subgroup_id) team: u32,\n" else "") + "}\n"

/**
 * Makes the passes of one scene. Every program gets the scene's numbers and the shared functions in front.
 *
 * @param exact whether a run is to repeat to the last bit. Sums of floats differ with the order they are added in, which on a GPU
 * is another every time, so then nothing is added atomically but whole numbers.
 */
internal class Passes(val gpu: Gpu, val scene: Scene, val exact: Boolean = false) : AutoCloseable {
    /** Whether programs may add floats atomically. */
    val addsFloats: Boolean = gpu.addsFloats && !exact

    private val bindings = ArrayList<GpuBindings>()

    /**
     * A pass that runs the entry point [entry] of [code] over [items] items, 64 to a workgroup.
     *
     * @param uses one letter per buffer: r for one the program reads, w for one it also writes.
     */
    fun pass(code: String, entry: String, items: Int, uses: String, vararg buffers: GpuBuffer): Pass {
        val (program, bound) = bound(code, entry, uses, buffers)
        return Pass(program, bound, groups(items))
    }

    /**
     * A pass whose program gives a whole workgroup to each of [items] items: workgroup `ROW * y + x` works on one.
     * See network.wgsl.
     */
    fun shared(code: String, entry: String, items: Int, uses: String, vararg buffers: GpuBuffer): Pass {
        val (program, bound) = bound(code, entry, uses, buffers)
        return Pass(program, bound, minOf(items, ROW), groups(items, ROW))
    }

    /** As [shared], with a program made ahead of time. */
    fun ahead(program: Ahead, items: Int, uses: String, vararg buffers: GpuBuffer): Pass {
        val (made, bound) = made(program.code, program.name.lowercase(), uses, buffers)
        return Pass(made, bound, minOf(items, ROW), groups(items, ROW))
    }

    /**
     * A pass over as many items as the GPU decides on its way, the [kind] of [allowed]. Where a GPU had better not size
     * its own work, the pass gets the most workgroups there can be, and those past what is allowed do nothing.
     */
    fun counted(allowed: Allowed, kind: Int, code: String, entry: String, uses: String, vararg buffers: GpuBuffer): CountedPass {
        val itself = gpu.sizesItsOwnWork
        val (program, bound) = if (itself) {
            bound(code, entry, uses, buffers)
        } else {
            bound(guarded(code, entry, 1 + buffers.size, COUNTS * kind), entry, uses + "r", arrayOf(*buffers, allowed.buffer))
        }
        return CountedPass(program, bound, allowed, kind, itself)
    }

    /** [code] with its entry point given up by every workgroup past the numbers that start [at] in buffer [binding]. */
    private fun guarded(code: String, entry: String, binding: Int, at: Int): String {
        val name = "fn $entry("
        val start = code.indexOf(name)
        require(start >= 0) { "there is no $entry in the program" }
        val body = code.indexOf("{\n", start) + 2
        // An entry point asks once at most for the number of its workgroup.
        val asked = GROUP_NUMBER.find(code.substring(start, body))?.groupValues?.get(1)
        val group = asked ?: "allowed_group"
        val asking = if (asked == null) "@builtin(workgroup_id) $group: vec3<u32>, " else ""
        return "@group(0) @binding($binding) var<storage, read> allowed: array<u32>;\n" + code.substring(0, start) + name +
            asking + code.substring(start + name.length, body) +
            "    if ($group.x >= allowed[$at] || $group.y >= allowed[${at + 1}]) {\n        return;\n    }\n" +
            code.substring(body)
    }

    private fun bound(code: String, entry: String, uses: String, buffers: Array<out GpuBuffer>): Pair<GpuProgram, GpuBindings> =
        made(enabled(code) + Scene.WGSL + Shaders.MATH + code, entry, uses, buffers)

    private fun made(code: String, entry: String, uses: String, buffers: Array<out GpuBuffer>): Pair<GpuProgram, GpuBindings> {
        require(uses.length == buffers.size) { "$entry was given ${buffers.size} buffers for the uses \"$uses\"" }
        val slots = listOf(Slot.UNIFORM) + uses.map { if (it == 'w') Slot.WRITE else Slot.READ }
        val program = gpu.program(entry, code, entry, slots)
        val bound = gpu.bindings(program, listOf(scene.buffer) + buffers.asList())
        bindings.add(bound)
        return program to bound
    }

    /** What [code] needs switched on, which WGSL wants said before everything else. */
    private fun enabled(code: String) =
        (if ("= f16;" in code) "enable f16;\n" else "") + if ("coop_mat" in code) "enable wgpu_cooperative_matrix;\n" else ""

    companion object {
        private val GROUP_NUMBER = Regex("""@builtin\(workgroup_id\) (\w+)""")

        /** Numbers a kind of pass has in [Allowed.buffer]. */
        const val COUNTS = 3

        /** Workgroups along x, as math.wgsl has it: a GPU takes 65,535 along one axis. */
        const val ROW = 32768
    }

    override fun close(): Unit = bindings.forEach { it.close() }
}

/**
 * Positions as the GPU keeps them: six whole numbers per point, its grid cell along x, y and z and then the bits of
 * what is left over as 32-bit floats. See `Point` in math.wgsl for why.
 */
internal object Points {
    /** The width of a grid cell, m. A power of two, so that a cell times a whole number is exact. */
    const val GRID: Double = 1.0 / 128

    /** Whole numbers per point. */
    const val SIZE: Int = 6

    /** Bytes per point. */
    const val BYTES: Long = 4L * SIZE

    fun pack(positions: DoubleArray): IntArray {
        val numbers = IntArray(2 * positions.size)
        for (i in positions.indices) {
            val cell = kotlin.math.round(positions[i] / GRID)
            numbers[SIZE * (i / 3) + i % 3] = cell.toInt()
            numbers[SIZE * (i / 3) + 3 + i % 3] = (positions[i] - cell * GRID).toFloat().toRawBits()
        }
        return numbers
    }

    fun unpack(numbers: IntArray): DoubleArray = DoubleArray(numbers.size / 2) {
        numbers[SIZE * (it / 3) + it % 3] * GRID + Float.fromBits(numbers[SIZE * (it / 3) + 3 + it % 3])
    }
}
