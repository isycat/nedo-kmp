package com.isycat.nedo.gpu

/**
 * How a workgroup multiplies matrices of 16-bit floats, [SIDE] by [SIDE] numbers at a time: on the cores a GPU has for
 * just that, as the NeDO reference does through Triton.
 */
internal interface MatrixCores {
    /** The kind of number the products are added up in, as WGSL names it: f16 or f32. */
    val sums: String

    /**
     * WGSL that leaves in `products` the product of a layer's weights and what is at [from]: for every vertex of
     * the tile [outputs] blocks of [SIDE] numbers, each the sum of [inputs] blocks' products.
     *
     * The weights are blocks of [SIDE] outputs by [SIDE] inputs, an input's weights side by side, from the vector
     * `first` of `weights` on. A block of outputs has [across] of them.
     */
    fun product(from: Source, outputs: Int, inputs: Int, across: Int): String

    /**
     * WGSL for the block's wide middle and back: what is in `normed` times the weights from the vector [widen] on, a
     * part at a time, through [bend], which every invocation does to what is in `products`, into `inner`, and that times
     * the weights from the vector [narrow] on. All parts' sum is left in `products`. Null where the cores have no way to
     * keep the sum, and the two layers are to be worked one by one.
     */
    fun middle(outputs: Int, widen: Int, narrow: Int, bend: String): String? = null

    companion object {
        /** Rows and columns of the matrices. */
        const val SIDE = 16

        /**
         * Invocations that multiply together. They must be one subgroup, and those of the GPUs that have such cores are
         * this wide.
         */
        const val LANES = 32
    }
}

/**
 * The real ones, which wgpu calls cooperative matrices. A GPU has them where [Gpu.matrixCores] says so, with sums of
 * [bits]. In a [tile] of more than [MatrixCores.SIDE] vertices every team works its own, and takes its weights from
 * `staged`, a step of [Staging] for each block of inputs.
 */
internal data class CooperativeMatrices(private val bits: Int, private val tile: Int) : MatrixCores {
    override val sums: String = "f$bits"
    private val staged = tile > MatrixCores.SIDE
    private val first = if (staged) "team * ${MatrixCores.SIDE}u" else "0u"

    /** Loads input block `i` of the team's vertices from [from]. */
    private fun load(name: String, from: Source, i: String) =
        "    let $name = coopLoad<coop_mat16x16<f16, B>>(&${from.at(first, "4u * $i")}, SPAN);\n"

    /** Adds the inputs [x], the block `i` of a layer, times its weights, which start at the vector [first], [across] blocks to a block of outputs. */
    private fun add(sum: String, x: String, outputs: Int, first: String, across: Int, i: String): String {
        // Every output is on its way at once, since the cores take long over each product and can start many.
        val products = (0 until outputs).joinToString("") { o ->
            val weights = if (staged) "staged[here + ${4 * o}u], STAGE_ROW" else "weights[$first + 64u * (${o * across}u + $i)], 4u"
            "    let w$o = coopLoad<coop_mat16x16<f16, A>>(&$weights);\n"
        } + (0 until outputs).joinToString("") { o -> "    $sum$o = coopMultiplyAdd(w$o, $x, $sum$o);\n" }
        return if (staged) {
            Staging(
                MatrixCores.SIDE * outputs,
                MatrixCores.LANES * tile / MatrixCores.SIDE,
            ).step(products)
        } else {
            "    {\n$products    }\n"
        }
    }

    // Not `var s: T;`, which naga would set to zero only once were this in a loop.
    private fun zero(sum: String, outputs: Int) =
        (0 until outputs).joinToString("") { o -> "    var $sum$o = coop_mat16x16<$sums, C>();\n" }

    private fun store(sum: String, outputs: Int) =
        (0 until outputs).joinToString("") { o -> "    coopStore($sum$o, &products[made($first, ${4 * o}u)], MADE_SPAN);\n" }

    override fun product(from: Source, outputs: Int, inputs: Int, across: Int): String = zero("s", outputs) +
        "    for (var i = 0u; i < ${inputs}u; i++) {\n" + load("x", from, "i") + add("s", "x", outputs, "first", across, "i") +
        "    }\n" + store("s", outputs)

    /** What goes in and the sum stay in registers from the first part to the last, as in the NeDO reference's fused kernel. */
    override fun middle(outputs: Int, widen: Int, narrow: Int, bend: String): String {
        val inputs = 0 until outputs
        val across = Layers.WIDER * outputs
        return zero("s", outputs) + inputs.joinToString("") { load("x$it", Source("normed"), "${it}u") } +
            "    for (var part = 0u; part < ${Layers.WIDER}u; part++) {\n    let wide = ${widen}u + 64u * part * ${outputs * outputs}u;\n" +
            zero("t", outputs) + inputs.joinToString("") { add("t", "x$it", outputs, "wide", outputs, "${it}u") } +
            store("t", outputs) + "    workgroupBarrier();\n" + bend + "    workgroupBarrier();\n" +
            "    for (var i = 0u; i < ${outputs}u; i++) {\n" + load("y", Source(if (staged) "normed" else "inner"), "i") +
            add("s", "y", outputs, "${narrow}u + 64u * part * ${outputs}u", across, "i") + "    }\n    }\n" +
            store("s", outputs)
    }
}
