package com.isycat.nedo.gpu

/**
 * How a workgroup of [lanes] invocations goes through the weights of a network [width] numbers wide so that each is
 * fetched once: in steps, each with the weights of 16 inputs for all outputs. While a step is worked, the next one's
 * weights are on their way. `weights` holds the steps one after the other, just as a program takes them, an input's weights
 * for all outputs side by side. See staged.wgsl.
 */
internal class Staging(width: Int, private val lanes: Int) {
    private val vectors = numbers(width, gap = 0) / 2 / 4
    private val each = (vectors / lanes).also { require(it * lanes == vectors) { "$lanes invocations can not share $vectors vectors" } }

    /** WGSL that does [body], which has its weights from the vector `here` of `staged` on, and goes on to the next step. */
    fun step(body: String): String = "    {\n    let here = steps_taken % 2u * HELD;\n" +
        "    let next = FIRST_WEIGHT + min(steps_taken + 1u, STEPS - 1u) * STAGE + lane;\n" +
        (0 until each).joinToString("") { "    let ahead$it = weights[next + ${it * lanes}u];\n" } + body +
        "    let there = (steps_taken + 1u) % 2u * HELD;\n    let mine = lane % LANES;\n" +
        (0 until each).joinToString("") { "    staged[there + ${place("mine + ${it * lanes}u")}] = ahead$it;\n" } +
        "    steps_taken++;\n    }\n    workgroupBarrier();\n"

    /** The place `stage_place` gives, written out so that a browser sees that it is in range and leaves out its check. */
    private fun place(i: String): String = "$i + ($i) / QUARTER * STAGE_GAP"

    companion object {
        /** Inputs whose weights a step takes. */
        const val INPUTS = MatrixCores.SIDE

        /**
         * How many weights a workgroup has room for at a time: those of the step it works, and of the next, with [gap] vectors
         * after each input's.
         */
        fun numbers(width: Int, gap: Int): Int = 2 * INPUTS * (width + 4 * gap)
    }
}
