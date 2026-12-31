package com.isycat.nedo.gpu

import com.isycat.nedo.sim.IntRows
import com.isycat.nedo.sim.OptimizerWeights

/**
 * How the network's work is shared out: a workgroup works on [tile] vertices at once.
 *
 * Its memory holds a state for each of them, with gaps between. NVIDIA's cards have that memory in 32 banks of four bytes,
 * and invocations that want different words of the same bank take turns. Without gaps the states of the vertices that a
 * subgroup reads at once would all start in one or two banks, since a state of 96 numbers fills whole rounds of them. The
 * NeDO reference twists its rows for the same reason, and other makers' cards have banks too.
 */
internal sealed interface Tiling : NetworkKind {
    val tile: Int

    /** For how many of the tile's vertices one invocation works. */
    val vertices: Int

    /** How many blocks of four of the state's [width] numbers it makes for each of them. */
    fun blocks(width: Int): Int

    /**
     * Whether a workgroup fetches each block of weights once, into the memory it shares, and all its invocations read it
     * there. See staged.wgsl.
     */
    val staged: Boolean

    /** Whether the wide middle of the block is worked in whole numbers of eight bits. See bytes.wgsl. */
    val bytes: Boolean get() = false

    /** The array that holds what goes from the first layer of a pair to the second. See `Layers.fused`. */
    val inner: String get() = "inner"

    /** Vectors left free after each input's weights where they are [staged]. */
    val stageGap: Int get() = 0

    /** Invocations in a workgroup, for a state [width] numbers wide. */
    fun lanes(width: Int): Int = width / (4 * blocks(width)) * (tile / vertices)

    override fun network(optimizer: GpuOptimizer, weights: OptimizerWeights, graph: IntRows): GpuNetwork =
        TiledNetwork(optimizer, weights, graph, this)

    companion object {
        /**
         * What suits [gpu] and a state [width] numbers wide: its matrix cores where it has them, and otherwise the
         * invocations' shares.
         */
        fun of(width: Int, gpu: Gpu): Tiling = Together.all(width, gpu).firstOrNull() ?: shares(width, gpu)

        /**
         * The invocations' shares where there are no matrix cores. A tile of 64 is left out even where it fits: by the GPU's own
         * clock its update took 0.72 ms on an NVIDIA L4 where that of 32 took 0.51, and it was slower on an RTX 4080 too. Where there are 16-bit floats the sums are of 16 bits too: a fifth of the update's instructions
         * only turned 16-bit numbers into 32-bit ones, and cloth comes to rest just as well without.
         */
        fun shares(width: Int, gpu: Gpu): Shares {
            val sums = if (gpu.halves) "f16" else "f32"
            return listOf(32, 16).map { Shares(it, blocks = 3, vertices = it / 8, sums, staged = true) }.firstOrNull { it.fits(width, gpu) }
                ?: Shares(8, blocks = 3, vertices = 2, sums)
        }

        /** The [shares] whose wide middle is worked in bytes, on a [gpu] that multiplies them. They take more of a workgroup's memory. */
        fun bytes(width: Int, gpu: Gpu): Shares? = listOf(32, 16, 8)
            .map { Shares(it, blocks = 3, vertices = maxOf(it / 8, 2), if (gpu.halves) "f16" else "f32", staged = it > 8, bytes = true) }
            .firstOrNull { gpu.multipliesBytes && it.fits(width, gpu) }
    }
}

/**
 * Each invocation makes [blocks] blocks of four outputs for [vertices] of the vertices, and keeps what it made to
 * itself. The more an invocation makes, the more use it has of each number it reads; the less it makes, the more
 * invocations there are to wait for memory side by side.
 *
 * @param sums the kind of number a layer's products are added up in, as WGSL names it. In f16 there is less for a GPU
 * to hold and to convert, and the proposals end up two and a half times as far from those of 32-bit weights.
 * @param bytes needs a GPU that [multiplies bytes][Gpu.multipliesBytes].
 */
internal data class Shares(
    override val tile: Int,
    val blocks: Int,
    override val vertices: Int,
    val sums: String = "f32",
    override val staged: Boolean = false,
    override val bytes: Boolean = false,
) : Tiling {
    override fun blocks(width: Int): Int = blocks

    /** Whether [gpu] has the memory for a workgroup's two states of each vertex, their sums for normalising, and the weights. */
    fun fits(width: Int, gpu: Gpu): Boolean {
        val real = if (gpu.halves) 2 else 4
        val sums = 8 * tile * width / (4 * blocks)
        val states = 2 * (tile * width + 4 * GAP * tile / vertices)
        // Two states and a mean of four numbers in one, and the largest number of each invocation's part of those.
        val means = tile / vertices
        val whole = if (bytes) 2 * tile * width + means * (width + 3 * 4 * GAP) + sums / 2 / tile * (tile + means) else 0
        return (states + (if (staged) Staging.numbers(width, stageGap) else 0)) * real + sums + whole <= gpu.workgroupMemory
    }

    companion object {
        /**
         * Vectors left free after the states of one invocation's vertices. Four invocations of a subgroup that read a
         * vector each of other vertices then find them in different banks, and where they write runs of eight, no more than
         * three meet in one.
         */
        const val GAP = 9
    }
}

/**
 * The invocations multiply together on [cores], 32 of them for every 16 vertices of a [tile], and share out the rest. A
 * tile wider than that has as many teams of them, which read their weights from the memory they share.
 */
internal data class Together(override val tile: Int, val cores: MatrixCores) : Tiling {
    /** Four invocations then share a vertex: enough to fill 32 bytes of 16-bit floats. More need room for more parts of sums. */
    override val vertices: Int = 2
    override val staged: Boolean = tile > MatrixCores.SIDE
    override val inner: String get() = if (staged) "normed" else "inner"
    override val stageGap: Int get() = GAP

    /** Vectors left free after what the cores make for each vertex. A row for the cores starts at a multiple of 16 bytes. */
    val madeGap: Int = if (cores.sums == "f32") 1 else GAP

    override fun blocks(width: Int): Int = width / 4 * MatrixCores.SIDE / MatrixCores.LANES / vertices

    private fun fits(width: Int, gpu: Gpu): Boolean {
        // What the cores make, and the sums for normalising. With staged weights one state is enough: see StagedMatrices.
        val made = tile * ((width + 4 * madeGap) * cores.sums.drop(1).toInt() / 8 + 8 * width / (4 * blocks(width)))
        val state = tile * (width + 4 * GAP)
        val states = if (staged) state + Staging.numbers(width, stageGap) else 2 * state
        return made + 2 * states <= gpu.workgroupMemory
    }

    companion object {
        /** Vectors of four 16-bit floats left free after a vertex's state. */
        const val GAP = 2

        /**
         * Every way of it that [gpu] can do, for a state [width] numbers wide, the best first. The widest tile fetches the
         * fewest weights, as the NeDO reference does with 64 vertices. On an NVIDIA L4 sums
         * in 32 bits were as good as free.
         */
        fun all(width: Int, gpu: Gpu): List<Together> = if (!gpu.halves) {
            emptyList()
        } else {
            listOf(64, 32, MatrixCores.SIDE).filter { it == MatrixCores.SIDE || gpu.team == MatrixCores.LANES }.flatMap { tile ->
                gpu.matrixCores.sortedDescending().map { Together(tile, CooperativeMatrices(it, tile)) }
            }.filter { it.fits(width, gpu) }
        }
    }
}
