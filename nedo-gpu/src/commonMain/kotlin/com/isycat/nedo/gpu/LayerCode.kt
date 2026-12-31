package com.isycat.nedo.gpu

/** Whether a layer is worked whole, or a quarter of its outputs or of its inputs at a time. */
internal enum class Part { WHOLE, OUTPUTS, INPUTS }

/** Where a layer reads what goes into it: from [array], in which each vertex of the tile has a state. */
internal data class Source(val array: String) {
    /** The place of vector [i] of the tile's vertex [v]. */
    fun at(v: String, i: String): String = "$array[place($v, $i)]"
}

/** Writes the network's layers out as WGSL functions, for one way of sharing the work out. See network.wgsl. */
internal abstract class LayerCode(protected val width: Int, private val sharing: Tiling) {
    /**
     * The layer [tensor] as a WGSL function [name], [from] there into what [into] does with `sum`, four outputs, at the
     * tile's slot `at`, the invocation's own slot `k`.
     */
    abstract fun layer(name: String, tensor: String, from: Source, into: String, inputs: Int = width, part: Part = Part.WHOLE): String

    /**
     * The block's wide middle and back as a WGSL function `middle`, from `normed` into `kept`, given the two layers'
     * tensors and what is done to the wide layer's `sum`. It is worked in parts, each as wide as the state, so that it
     * never lies there whole.
     */
    open fun middle(widen: String, narrow: String, bent: String): String =
        layer("widen", widen, Source("normed"), "${sharing.inner}[at] = $bent;", part = Part.OUTPUTS) +
            layer("narrow", narrow, Source(sharing.inner), "kept[k] += sum;", part = Part.INPUTS) +
            "fn middle(lane: u32) {\n    for (var part = 0u; part < ${Layers.WIDER}u; part++) {\n        widen(lane, part);\n" +
            "        workgroupBarrier();\n        narrow(lane, part);\n        workgroupBarrier();\n    }\n}\n"

    /**
     * The mean of what an invocation's vertices hear, in `heard`, from the states that start at [states]. All it reads
     * for the next neighbour of each vertex it reads at once: one after the other, it would mostly wait for memory.
     */
    fun hear(states: String): String {
        val vertices = 0 until sharing.vertices
        val slots = vertices.flatMap { a -> (0 until sharing.blocks(width)).map { b -> a to b } }
        val text = StringBuilder("var<private> heard: array<vec4<f32>, SLOTS>;\n\nfn hear(first: u32, lane: u32) {\n")
        text.append("    let mine = first + lane / ACROSS * VERTICES;\n    let i = lane % ACROSS;\n")
        for (a in vertices) {
            text.append("    let v$a = min(mine + ${a}u, scene.cloth - 1u);\n    let start$a = graph_start[v$a];\n")
            text.append("    let count$a = graph_start[v$a + 1u] - start$a;\n")
        }
        for ((a, b) in slots) text.append("    var s${a}_$b = vec4<f32>();\n")
        text.append("    let most = ${vertices.drop(1).fold("count0") { most, a -> "max($most, count$a)" }};\n")
        text.append("    for (var n = 0u; n < MANY; n++) {\n        if (n >= most) {\n            break;\n        }\n")
        for (a in vertices) text.append("        let other$a = graph_items[start$a + min(n, count$a - 1u)] * QUARTER + i;\n")
        for ((a, b) in slots) text.append("        let x${a}_$b = $states + other$a + ${b}u * ACROSS];\n")
        for ((a, b) in slots) text.append("        s${a}_$b += select(vec4<f32>(), vec4<f32>(x${a}_$b), n < count$a);\n")
        text.append("    }\n")
        for ((k, slot) in slots.withIndex()) {
            val (a, b) = slot
            text.append("    heard[$k] = select(vec4<f32>(), s${a}_$b / f32(count$a), mine + ${a}u < scene.cloth);\n")
        }
        return text.append("}\n").toString()
    }
}

/**
 * The invocations of a workgroup share the outputs and the tile's vertices out between them, an equal share
 * each. Everything one of them adds up is a variable of its own, not an array, which a GPU would keep in memory.
 *
 * @param weightsOf the vector of `weights` a layer's weights start at.
 * @param biasOf the vector of `numbers` its bias starts at.
 */
internal class SharedLayers(
    width: Int,
    private val tiling: Shares,
    private val weightsOf: (String) -> Int,
    private val biasOf: (String) -> Int,
) : LayerCode(width, tiling) {
    private val quarter = width / Layers.BLOCK
    private val blocks = tiling.blocks
    private val verticesALane = tiling.vertices
    private val across = quarter / tiling.blocks
    private val staging by lazy { Staging(width, tiling.lanes(width)) }
    private val four = "vec4<${tiling.sums}>"

    /** Vectors from where the states of one invocation's vertices start to where the next group's do. See `place`. */
    private val span = verticesALane * quarter + Shares.GAP

    /**
     * Where vector [i] of the invocation's vertex [v] lies, as `place` has it. Written out from what is plainly in range: a
     * browser then leaves out its check on every read, which it can not where a function works the place out.
     */
    private fun ownPlace(v: Int, i: String): String = "own + ${v * quarter}u + $i"

    override fun middle(widen: String, narrow: String, bent: String): String = if (!tiling.bytes) {
        Shaders.NOT_BYTES + super.middle(widen, narrow, bent)
    } else {
        val to = "part * QUARTER + quarter_of(lane, k)"
        val given = "exact[k] = nearly_gelu4(sum) * numbers[NARROW_SCALE + $to] + numbers[NARROW_SHIFT + $to];"
        Shaders.BYTES +
            byBytes(
                "widen",
                "into_widen",
                "widen_units[a] * numbers[WIDEN_UNITS + $to] + numbers[WIDEN_BIAS + $to]",
                given,
                fine = false,
            ) +
            byBytes("narrow", "into_narrow", "numbers[NARROW_UNITS + $to]", "kept[k] += sum;", fine = true)
    }

    /**
     * A part of a layer in whole numbers, as `ByteLayer` has packed it, as a WGSL function [name] that reads the array [from].
     * [rest] is what the sum of products, a whole number, is still multiplied by, and what is added. The low bytes of [fine]
     * weights are for the mean of the invocation's vertices: see bytes.wgsl.
     */
    private fun byBytes(name: String, from: String, rest: String, into: String, fine: Boolean): String {
        val made = (0 until blocks).flatMap { b -> (0 until verticesALane).map { v -> b to v } }
        val vertices = (0 until verticesALane).map { "$it" }
        val steps = width / ByteLayer.STEP
        val sums = made.map { (b, v) -> "${b}_$v" } + if (fine) (0 until blocks).map { "${it}_low" } else emptyList()
        val each = "    for (var i = 0u; i < ${steps}u; i++) {\n"
        // An output's weights for the inputs of a step are one vector, and those of invocations next to each other a run of them.
        val block = "        let block = ${name.uppercase()} + (part * ${steps}u + i) * ${if (fine) 2 else 1}u * WIDTH + o;\n"
        val high = each + block + vertices.joinToString("") { v -> vectors("x$v", from, ownPlace(v.toInt(), "4u * i")) } +
            (0 until blocks).joinToString("") { b -> products(vertices, b, b * across) } + "    }\n"
        // By itself, or a GPU has to hold twice the weights in registers at once.
        val low = each + block + vectors("xlow", "into_low", "lane % LANES / ${across}u * MEAN_SPAN + 4u * i") +
            (0 until blocks).joinToString("") { b -> products(listOf("low"), b, width + b * across) } + "    }\n"
        val given = made.joinToString("") { (b, v) ->
            val sum = "vec4<f32>(s${b}_$v)" + if (fine) " * 256.0 * narrow_units[a] + vec4<f32>(s${b}_low) * low_unit" else ""
            "    {\n        let a = ${v}u;\n        let k = ${v * blocks + b}u;\n        let sum = ($sum) * $rest;\n        $into\n    }\n"
        }
        return "fn $name(lane: u32, part: u32) {\n    let o = lane % ${across}u;\n    let own = lane % LANES / ${across}u * ${span}u;\n" +
            sums.joinToString("") { "    var s$it = vec4<i32>();\n" } +
            high + (if (fine) low else "") + "$given}\n"
    }

    /** Reads what a step of [byBytes] multiplies, from [first] on, into [name] with `_0` and on behind it. */
    private fun vectors(name: String, from: String, first: String): String =
        (0 until ByteLayer.STEP / Layers.BLOCK).joinToString("") { "        let ${name}_$it = $from[$first + ${it}u];\n" }

    /** What a step of [byBytes] adds to the sums of block [b] for each of [vertices], by weights that lie [at] vectors into the step's. */
    private fun products(vertices: List<String>, b: Int, at: Int): String {
        val name = "w${b}_${vertices.first()}"
        val weights = (0 until Layers.BLOCK).joinToString("") { "        let ${name}_$it = bytes[block + ${at + it * quarter}u];\n" }
        return weights + vertices.joinToString("") { v ->
            (0 until ByteLayer.STEP / Layers.BLOCK).joinToString("") { q ->
                val products = (0 until Layers.BLOCK).joinToString { "dot4I8Packed(x${v}_$q, ${name}_$it.${"xyzw"[q]})" }
                "        s${b}_$v += vec4<i32>($products);\n"
            }
        }
    }

    /** Reads vector [i] of each of the invocation's vertices, into `x0` and on. */
    private fun states(from: Source, i: String): String =
        (0 until verticesALane).joinToString("") { v -> "        let x$v = $four(${from.array}[${ownPlace(v, i)}]);\n" }

    override fun layer(name: String, tensor: String, from: Source, into: String, inputs: Int, part: Part): String {
        val wholeInputs = if (part == Part.INPUTS) Layers.WIDER * quarter else Layers.blocksOf(inputs)
        val bias = "numbers[${biasOf(tensor)}u + ${if (part == Part.OUTPUTS) "part * QUARTER + " else ""}o"
        val text = StringBuilder()
        text.append("fn $name(lane: u32${if (part == Part.WHOLE) "" else ", part: u32"}) {\n")
        text.append("    let o = lane % ${across}u;\n    let own = lane % LANES / ${across}u * ${span}u;\n")
        val outputs = if (part == Part.OUTPUTS) "(part * QUARTER + o)" else "o"
        val skipped = if (part == Part.INPUTS) " + part * QUARTER" else ""
        text.append("    let block = ${weightsOf(tensor)}u + 4u * ($outputs * ${wholeInputs}u$skipped);\n")
        for (b in 0 until blocks) {
            for (v in 0 until verticesALane) {
                // The narrow layer's bias is added once, not with each part of its inputs.
                text.append("    var s${b}_$v = ${if (part == Part.INPUTS) "$four()" else "$four($bias + ${b * across}u])"};\n")
            }
        }
        text.append(if (tiling.staged) stagedProducts(from, inputs) else products(from, Layers.blocksOf(inputs), wholeInputs))
        for (b in 0 until blocks) {
            for (v in 0 until verticesALane) {
                text.append(
                    "    {\n        let at = ${ownPlace(v, "o + ${b * across}u")};\n        let k = ${v * blocks + b}u;\n" +
                        "        let sum = vec4<f32>(s${b}_$v);\n        $into\n    }\n",
                )
            }
        }
        return text.append("}\n").toString()
    }

    /** The loop over the [inputs] of a layer, a step of [Staging] for every 16. Blocks of outputs are then 16 wide too. */
    private fun stagedProducts(from: Source, inputs: Int): String {
        val quarters = minOf(Layers.blocksOf(inputs), Staging.INPUTS / Layers.BLOCK)
        val some = (0 until quarters).joinToString("") { q ->
            "    {\n" +
                states(from, "4u * i + ${q}u") +
                (0 until blocks).joinToString("") { b ->
                    (0 until Layers.BLOCK).joinToString("") { i ->
                        "        let w${b}_$i = $four(staged[here + ${4 * q + i}u * STAGE_ROW + o + ${b * across}u]);\n"
                    } +
                        sums(b)
                } + "    }\n"
        }
        return "    for (var i = 0u; i < ${Layers.blocksOf(inputs, Staging.INPUTS)}u; i++) {\n" + staging.step(some) + "    }\n"
    }

    /** Adds four inputs' share to block [b] of the outputs of all vertices. */
    private fun sums(b: Int): String = (0 until verticesALane).joinToString("") { v ->
        // One sum after the other: each is one multiply-and-add on a GPU, where a sum of four products is five steps.
        // In 16 bits every sum of its own would also be a rounding of its own.
        val terms = "xyzw".mapIndexed { i, axis -> "w${b}_$i * x$v.$axis" }
        (if (tiling.sums == "f32") terms else listOf(terms.joinToString(" + "))).joinToString("") { "        s${b}_$v += $it;\n" }
    }

    /** The loop over [inputs] of a layer's [wholeInputs] blocks of inputs that adds up [blocks] blocks of outputs. */
    private fun products(from: Source, inputs: Int, wholeInputs: Int): String {
        val text = StringBuilder()
        text.append("    for (var i = 0u; i < ${inputs}u; i++) {\n")
        text.append(states(from, "i"))
        for (b in 0 until blocks) {
            text.append("        let k$b = block + 4u * (${b * across * wholeInputs}u + i);\n")
            for (i in 0 until Layers.BLOCK) text.append("        let w${b}_$i = $four(weights[k$b + ${i}u]);\n")
            text.append(sums(b))
        }
        text.append("    }\n")
        return text.toString()
    }
}

/**
 * The invocations of a workgroup multiply together on the GPU's matrix cores, and then share out what is done to
 * each output.
 *
 * @param weightsOf the vector of `weights` a layer's weights start at.
 * @param biasOf the vector of `numbers` its bias starts at.
 */
internal class MatrixLayers(
    width: Int,
    private val tiling: Together,
    private val weightsOf: (String) -> Int,
    private val biasOf: (String) -> Int,
) : LayerCode(width, tiling) {
    private val outputs = width / MatrixCores.SIDE

    override fun layer(name: String, tensor: String, from: Source, into: String, inputs: Int, part: Part): String {
        val across = if (part == Part.INPUTS) Layers.WIDER * outputs else Layers.blocksOf(inputs, MatrixCores.SIDE)
        val skipped = when (part) {
            Part.WHOLE -> ""
            Part.OUTPUTS -> " + 64u * part * ${outputs * across}u"
            Part.INPUTS -> " + 64u * part * ${outputs}u"
        }
        // The narrow layer's bias is added once, not with each part of its inputs.
        val bias = when (part) {
            Part.WHOLE -> " + numbers[${biasOf(tensor)}u + quarter_of(lane, k)]"
            Part.OUTPUTS -> " + numbers[${biasOf(tensor)}u + part * QUARTER + quarter_of(lane, k)]"
            Part.INPUTS -> ""
        }
        return "fn $name(lane: u32${if (part == Part.WHOLE) "" else ", part: u32"}) {\n" +
            "    let first = ${weightsOf(tensor)}u$skipped;\n" +
            tiling.cores.product(from, outputs, Layers.blocksOf(inputs, MatrixCores.SIDE), across) +
            "    workgroupBarrier();\n    for (var k = 0u; k < SLOTS; k++) {\n" + SLOT +
            "        let sum = made_here$bias;\n        $into\n    }\n" +
            // The next part of the same layer overwrites `products`.
            (if (part == Part.INPUTS) "    workgroupBarrier();\n" else "") + "}\n"
    }

    override fun middle(widen: String, narrow: String, bent: String): String {
        val bend = "    for (var k = 0u; k < SLOTS; k++) {\n" + SLOT +
            "        let sum = made_here + numbers[${biasOf(widen)}u + part * QUARTER + quarter_of(lane, k)];\n" +
            "        ${tiling.inner}[at] = $bent;\n    }\n"
        val through = tiling.cores.middle(outputs, weightsOf(widen), weightsOf(narrow), bend)
            ?: return Shaders.NOT_BYTES + super.middle(widen, narrow, bent)
        return Shaders.NOT_BYTES + "fn middle(lane: u32) {\n$through    workgroupBarrier();\n    for (var k = 0u; k < SLOTS; k++) {\n" +
            "        kept[k] += vec4<f32>(products[made(vertex_of(lane, k), quarter_of(lane, k))]);\n    }\n}\n"
    }

    private companion object {
        /** What the cores made for an invocation's slot k, and where the state in it goes. */
        const val SLOT = "        let at = place(vertex_of(lane, k), quarter_of(lane, k));\n" +
            "        let made_here = vec4<f32>(products[made(vertex_of(lane, k), quarter_of(lane, k))]);\n"
    }
}
