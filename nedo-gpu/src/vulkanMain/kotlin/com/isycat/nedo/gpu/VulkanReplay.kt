package com.isycat.nedo.gpu

import com.isycat.nedo.gpu.vulkan.VkCommandBuffer
import kotlinx.cinterop.invoke

/**
 * Hands work that came before over again as it was recorded then. Recording a time step with many proposals takes the processor longer than some
 * of them take the GPU, also those that the GPU then leaves out. CUDA does the same with its graphs: see [CudaGpu].
 */
internal class VulkanReplay(private val work: VulkanWork) {
    /** A piece of work. Two are the same when they do the same with the same memory. */
    private sealed interface Piece {
        data class Run(val program: GpuProgram, val bindings: GpuBindings, val groups: Int, val rows: Int) : Piece

        data class Counted(val program: GpuProgram, val bindings: GpuBindings, val counts: GpuBuffer, val offset: Long) : Piece

        data class Copy(val from: GpuBuffer, val to: GpuBuffer, val bytes: Long, val fromOffset: Long, val toOffset: Long) : Piece

        data class OnlyIf(val flag: GpuBuffer, val offset: Long, val work: List<Piece>) : Piece
    }

    private class Recorded(val pieces: List<Piece>, val commands: VkCommandBuffer)

    /** The latest first, which is the likeliest to come again. */
    private val recorded = ArrayDeque<Recorded>()

    /** Collects work, and records it when it is handed over, unless it was before. */
    fun encoder(): GpuEncoder = Collecting()

    private fun submit(pieces: List<Piece>) {
        val known = recorded.indexOfFirst { it.pieces == pieces }
        val one = if (known >= 0) recorded.removeAt(known) else record(pieces)
        recorded.addFirst(one)
        work.submit(one.commands, again = true)
        if (recorded.size > REMEMBERED) work.drop(recorded.removeLast().commands)
    }

    private fun record(pieces: List<Piece>): Recorded {
        val commands = work.commands(again = true)
        val encoder = VulkanEncoder(work, commands)
        pieces.forEach { encoder.record(it) }
        work.calls.end(commands).orFail("finish commands")
        return Recorded(pieces, commands)
    }

    private fun GpuEncoder.record(piece: Piece): Unit = when (piece) {
        is Piece.Run -> run(piece.program, piece.bindings, piece.groups, piece.rows)
        is Piece.Counted -> run(piece.program, piece.bindings, piece.counts, piece.offset)
        is Piece.Copy -> copy(piece.from, piece.to, piece.bytes, piece.fromOffset, piece.toOffset)
        is Piece.OnlyIf -> onlyIf(piece.flag, piece.offset) { piece.work.forEach { record(it) } }
    }

    private inner class Collecting : GpuEncoder {
        private val all = ArrayList<Piece>()
        private var pieces = all

        override fun run(program: GpuProgram, bindings: GpuBindings, groups: Int, rows: Int) {
            pieces.add(Piece.Run(program, bindings, groups, rows))
        }

        override fun run(program: GpuProgram, bindings: GpuBindings, counts: GpuBuffer, offset: Long) {
            pieces.add(Piece.Counted(program, bindings, counts, offset))
        }

        override fun copy(from: GpuBuffer, to: GpuBuffer, bytes: Long, fromOffset: Long, toOffset: Long) {
            pieces.add(Piece.Copy(from, to, bytes, fromOffset, toOffset))
        }

        override fun onlyIf(flag: GpuBuffer, offset: Long, work: () -> Unit) {
            val around = pieces
            val inside = ArrayList<Piece>()
            pieces = inside
            work()
            pieces = around
            pieces.add(Piece.OnlyIf(flag, offset, inside))
        }

        override fun submit(): Unit = submit(all)
    }

    private companion object {
        /** How much work is remembered to see whether it comes again. */
        const val REMEMBERED = 8
    }
}
