package com.isycat.nedo.gpu

import com.isycat.nedo.gpu.cuda.NedoCudaConditionalNode
import com.isycat.nedo.gpu.cuda.NedoCudaCopyNode
import com.isycat.nedo.gpu.cuda.NedoCudaKernelNode
import com.isycat.nedo.gpu.cuda.NedoCudaSide
import kotlinx.cinterop.COpaquePointer
import kotlinx.cinterop.COpaquePointerVar
import kotlinx.cinterop.MemScope
import kotlinx.cinterop.ULongVar
import kotlinx.cinterop.alloc
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.allocArrayOf
import kotlinx.cinterop.convert
import kotlinx.cinterop.get
import kotlinx.cinterop.invoke
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.pointed
import kotlinx.cinterop.ptr
import kotlinx.cinterop.set
import kotlinx.cinterop.value

/** A piece of work for the card. Two are the same when they do the same with the same memory. */
internal sealed interface CudaWork {
    /** In [groups] workgroups along x and [rows] along y, or where [counts] is not zero in as many as the three numbers there say. */
    data class Run(val program: CudaProgram, val bindings: CudaBindings, val groups: Int, val rows: Int, val counts: Long) : CudaWork

    data class Copy(val from: Long, val to: Long, val bytes: Long) : CudaWork

    /** What follows up to the matching [EndIf] does nothing while the number at [flag] is zero. */
    data class If(val flag: Long) : CudaWork

    data object EndIf : CudaWork
}

/**
 * Work the card replays by itself. The NeDO reference captures its whole time step as a CUDA graph, in which a search is a
 * part that runs only when a number on the card says so. Here the graph is made of the same work as elsewhere.
 */
internal class CudaGraph(private val gpu: CudaGpu, val work: List<CudaWork>) {
    private val graph: COpaquePointer
    private val replayed: COpaquePointer

    /** A graph, or a conditional part of one, that pieces are added to one after another. */
    private class Chain(val graph: COpaquePointer, var last: COpaquePointer? = null)

    init {
        graph = memScoped {
            val made = alloc<COpaquePointerVar>()
            gpu.calls.makeGraph(made.ptr, 0u).cudaOrFail("make a graph")
            made.value!!
        }
        // Every condition's handle belongs to the whole graph. What is under it goes into its part.
        val chains = mutableListOf(Chain(graph))
        for (piece in work) {
            when (piece) {
                is CudaWork.Run -> kernel(chains.last(), piece)
                is CudaWork.Copy -> copy(chains.last(), piece)
                is CudaWork.If -> chains += Chain(conditional(chains.last(), piece.flag))
                is CudaWork.EndIf -> chains.removeLast()
            }
        }
        check(chains.size == 1) { "a condition has no end" }
        replayed = memScoped {
            val made = alloc<COpaquePointerVar>()
            gpu.calls.instantiate(made.ptr, graph, 0u).cudaOrFail("make a graph ready")
            made.value!!
        }
    }

    fun launch(): Unit = gpu.calls.replay(replayed, gpu.stream).cudaOrFail("replay work")

    fun close() {
        gpu.calls.destroyReplayed(replayed)
        gpu.calls.destroyGraph(graph)
    }

    /** Has [add] make a node that waits for the last of [chain], where there is one. */
    private fun MemScope.next(chain: Chain, add: (COpaquePointerVar, COpaquePointerVar?, ULong) -> Int) {
        val made = alloc<COpaquePointerVar>()
        val before = chain.last?.let { last -> alloc<COpaquePointerVar>().also { it.value = last } }
        add(made, before, if (before == null) 0u else 1u).cudaOrFail("add to a graph")
        chain.last = made.value
    }

    private fun kernel(chain: Chain, run: CudaWork.Run) = memScoped {
        val counts = alloc<ULongVar>()
        counts.value = run.counts.convert()
        val blocks = gpu.blocks(run)
        val parameters = allocArrayOf<COpaquePointer>(run.bindings.table, counts.ptr)
        next(chain) { made, before, count ->
            val node = alloc<NedoCudaKernelNode>()
            node.function = run.program.way(run.counts != 0L)
            for (axis in 0 until AXES) {
                node.grid[axis] = blocks[axis].convert()
                node.block[axis] = run.program.workgroup[axis].convert()
            }
            node.parameters = parameters
            gpu.calls.addKernel(made.ptr, chain.graph, before?.ptr, count, node.ptr)
        }
    }

    private fun copy(chain: Chain, copy: CudaWork.Copy) = memScoped {
        fun NedoCudaSide.on(address: Long) {
            type = ON_THE_CARD
            device = address.convert()
            pitch = copy.bytes.convert()
            height = 1u
        }
        next(chain) { made, before, count ->
            val node = alloc<NedoCudaCopyNode>()
            node.from.on(copy.from)
            node.to.on(copy.to)
            node.width = copy.bytes.convert()
            node.height = 1u
            node.depth = 1u
            gpu.calls.addCopy(made.ptr, chain.graph, before?.ptr, count, node.ptr, gpu.context)
        }
    }

    /** Adds a part that runs when the number at [flag] is not zero, and gives the graph that is that part. */
    private fun conditional(chain: Chain, flag: Long): COpaquePointer = memScoped {
        val handle = alloc<ULongVar>()
        gpu.calls.makeHandle(handle.ptr, graph, gpu.context, 0u, BACK_TO_NO).cudaOrFail("make a condition")
        val at = alloc<ULongVar>()
        at.value = flag.convert()
        val parameters = allocArrayOf<COpaquePointer>(handle.ptr, at.ptr)
        next(chain) { made, before, count ->
            val node = alloc<NedoCudaKernelNode>()
            node.function = gpu.condition
            for (axis in 0 until AXES) {
                node.grid[axis] = 1u
                node.block[axis] = 1u
            }
            node.parameters = parameters
            gpu.calls.addKernel(made.ptr, chain.graph, before?.ptr, count, node.ptr)
        }
        val node = alloc<NedoCudaConditionalNode>()
        node.type = CONDITIONAL
        node.handle = handle.value
        node.condition = IF
        node.size = 1u
        node.context = gpu.context
        next(chain) { made, before, count -> gpu.calls.addNode(made.ptr, chain.graph, before?.ptr, null, count, node.ptr) }
        checkNotNull(node.bodies?.pointed?.value) { "a conditional part of a graph came without room for its work" }
    }

    private companion object {
        const val AXES = 3
        const val ON_THE_CARD = 2
        const val CONDITIONAL = 13
        const val IF = 0

        /** The condition goes back to not holding whenever the graph is launched. */
        const val BACK_TO_NO = 1u
    }
}
