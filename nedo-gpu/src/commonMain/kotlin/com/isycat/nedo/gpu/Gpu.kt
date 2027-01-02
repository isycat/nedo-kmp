package com.isycat.nedo.gpu

import kotlin.coroutines.resume
import kotlin.coroutines.suspendCoroutine

/**
 * Opens the fastest GPU for computing, or with [onProcessor] the processor's stand-in for one. [done] is called with
 * it, or with null where there is nothing to compute with: before this returns on a desktop, later in a browser.
 *
 * [onError] is told what WebGPU rejects while the device is used, on any thread.
 */
public expect fun openGpu(onProcessor: Boolean = false, onError: (String) -> Unit, done: (Gpu?) -> Unit)

/**
 * What the library needs of a platform's WebGPU to compute on a GPU: memory there, programs that work on it, and a way
 * to read results back. The library opens its own device for this and shares it with nobody: a renderer beside it has
 * its own.
 *
 * Nothing here waits for the GPU. Work is handed over with [GpuEncoder.submit] and runs in the order given. What is
 * read back arrives later, through the function given to [read].
 */
public interface Gpu : AutoCloseable {
    /** The graphics API and the device, such as "Vulkan (GeForce RTX 4080)". */
    public val name: String

    /** Whether the processor stands in for a GPU, as it does where there is none. */
    public val onProcessor: Boolean

    /** The most bytes one buffer can hold and a program still work on all of it. */
    public val largestBuffer: Long

    /** Whether programs can work in 16-bit floats, with `enable f16`. */
    public val halves: Boolean

    /**
     * The cores the GPU has for multiplying matrices of 16 by 16 16-bit floats, which programs use with
     * `enable wgpu_cooperative_matrix`: how many bits their sums can have, 16, 32, either, or nothing where there are no
     * such cores. Browsers do not offer them yet.
     */
    public val matrixCores: Set<Int> get() = emptySet()

    /**
     * The ways in which programs can work on what matrix cores make, most of them while it is in registers. [program] then knows
     * those made ahead of time for them: see [Ahead].
     */
    public val multiplies: Set<Products> get() = emptySet()

    /**
     * Whether [program] knows the network's programs written for CUDA, which use an NVIDIA card's matrix cores as the NeDO
     * reference does: see [Fused].
     */
    public val runsFused: Boolean get() = false

    /**
     * Whether programs can multiply and add up four pairs of 8-bit whole numbers at a time, with WGSL's `dot4I8Packed`. How
     * fast that is depends on the GPU.
     */
    public val multipliesBytes: Boolean get() = true

    /** How many buffers of storage a program can use at once: WebGPU promises eight. */
    public val buffersAtOnce: Int get() = 8

    /** Whether [GpuEncoder.onlyIf] leaves work out. Otherwise that work is there and finds nothing to do, which takes its time. */
    public val leavesOut: Boolean get() = false

    /** Whether programs can add to a 32-bit float in a buffer atomically, as WGSL's `atomicAdd` on an `atomic<f32>`. */
    public val addsFloats: Boolean get() = false

    /**
     * How many invocations the GPU runs in step, as WebGPU's subgroups, where programs can let them hand each other
     * numbers and this is known before they run: a power of two up to 32. Otherwise 0.
     */
    public val team: Int get() = 0

    /**
     * Whether it costs next to nothing that the GPU sets the number of workgroups of work to come. A browser checks
     * every such number before the GPU may use it: 0.7 ms a time in Chrome on an NVIDIA L4, where a time step has 200.
     */
    public val sizesItsOwnWork: Boolean get() = true

    /** The most bytes the invocations of one workgroup can share. */
    public val workgroupMemory: Int

    /**
     * Memory on the GPU, [bytes] long, a multiple of 4. Programs read and write it as a storage buffer, or with
     * [uniform] read it as a uniform buffer. A storage buffer can also say how many workgroups a program runs in.
     */
    public fun buffer(label: String, bytes: Long, uniform: Boolean = false): GpuBuffer

    /** Copies the first [count] numbers of [data] into [buffer], starting [offset] bytes in. */
    public fun write(buffer: GpuBuffer, data: FloatArray, count: Int = data.size, offset: Long = 0)

    /** Copies the first [count] numbers of [data] into [buffer], starting [offset] bytes in. */
    public fun write(buffer: GpuBuffer, data: IntArray, count: Int = data.size, offset: Long = 0)

    /**
     * A compute program: the entry point [entry] of the WGSL in [code]. [slots] says how it uses each buffer of its
     * group 0, in the order of their binding numbers. The same code, entry and slots give the same program again, and
     * a program lives until the device is closed. Where it [multiplies], [code] may also name one of [Ahead].
     */
    public fun program(label: String, code: String, entry: String, slots: List<Slot>): GpuProgram

    /** The buffers one run of [program] works on, one for each of its slots, in the same order. */
    public fun bindings(program: GpuProgram, buffers: List<GpuBuffer>): GpuBindings

    /** Records work to hand to the GPU together. */
    public fun encoder(): GpuEncoder

    /**
     * Reads [count] 32-bit floats of [buffer] from [offset] bytes in, as they are once everything submitted before
     * this call has run. [done] is called with them later: from [poll] on a desktop, by the browser on the web.
     */
    public fun read(buffer: GpuBuffer, count: Int, offset: Long = 0, done: (FloatArray) -> Unit)

    /** As [read], for 32-bit integers. */
    public fun readInts(buffer: GpuBuffer, count: Int, offset: Long = 0, done: (IntArray) -> Unit)

    /**
     * Lets finished reads report back. With [wait], on a desktop, it first waits for the GPU to finish everything it
     * was handed. In a browser the page cannot wait, and this does nothing: reads report back on their own.
     */
    public fun poll(wait: Boolean = false)
}

/**
 * The size of a team as [Gpu.team] has it, for subgroups of [least] to [most] invocations. Where a program [can say][pins] how
 * large its own are, they are of 16 at least: Intel's GPUs have room for few numbers in a subgroup of 32, and AMD's have none smaller.
 */
internal fun teamOf(least: Int, most: Int, pins: Boolean = false): Int = when {
    least == most && least in 2..MOST_TEAM && least.countOneBits() == 1 -> least
    pins && least <= MOST_TEAM && most >= USUAL_TEAM -> maxOf(least, USUAL_TEAM)
    else -> 0
}

private const val MOST_TEAM = 32
private const val USUAL_TEAM = 16

/** How a program uses one of its buffers: reads it, reads and writes it, or reads it as uniforms. */
public enum class Slot { READ, WRITE, UNIFORM }

/**
 * The programs that are not WGSL but SPIR-V, made ahead of time as tools/spirv describes. Each is asked for by [code],
 * which stands where a program's WGSL does.
 */
internal enum class Ahead(val products: Products) {
    ENCODE(Products.NVIDIA),
    UPDATE(Products.NVIDIA),
    ENCODE_ANY_MAKER(Products.ANY_MAKER),
    UPDATE_ANY_MAKER(Products.ANY_MAKER),
    ENCODE_PLAIN_16(Products.PLAIN_16),
    UPDATE_PLAIN_16(Products.PLAIN_16),
    ENCODE_PLAIN_8(Products.PLAIN_8),
    UPDATE_PLAIN_8(Products.PLAIN_8),
    ;

    val code: String = "// made ahead: $name"

    companion object {
        /** The program that [code] asks for, or null where it is WGSL. */
        fun of(code: String): Ahead? = entries.firstOrNull { it.code == code }
    }
}

/**
 * What the programs made ahead of time do with what matrix cores make: `WAY` and `ROWS` in registers.glsl.
 *
 * @param lanes invocations in a subgroup that multiplies together. In smaller ones more of them do the same.
 */
public enum class Products(internal val lanes: Int) {
    /**
     * Keep it in registers, with VK_NV_cooperative_matrix2. The library never does: CUDA is faster on NVIDIA's cards. Tests have it, to
     * show what the ways for any maker should come to.
     */
    NVIDIA(32),

    /** Keep it in registers with VK_EXT_cooperative_matrix_maintenance1, which any maker's GPU may have. */
    ANY_MAKER(32),

    /** Keep the sums there, but pass results on through shared memory, in matrices of 16 vertices, as AMD's GPUs have them. */
    PLAIN_16(32),

    /** As [PLAIN_16], in matrices of 8 vertices by 16 numbers, as Intel's GPUs have them from the second generation of Xe on. */
    PLAIN_8(16),
}

/** Memory on the GPU. Closing it frees the memory once the work that uses it has run. */
public interface GpuBuffer : AutoCloseable {
    public val bytes: Long
}

public interface GpuProgram

/** Keeps the programs of one device, so that the same code is compiled once. */
internal class ProgramCache<P : GpuProgram> {
    private val programs = HashMap<String, P>()

    fun get(code: String, entry: String, slots: List<Slot>, make: () -> P): P = programs.getOrPut("$entry $slots $code", make)

    fun all(): Collection<P> = programs.values
}

public interface GpuBindings : AutoCloseable

/** Records work for the GPU. Nothing runs before [submit]. */
public interface GpuEncoder {
    /**
     * Runs [program] on [bindings] in [groups] workgroups along x and [rows] along y. A program of workgroup size 64
     * that handles one item per invocation needs `(items + 63) / 64` of them.
     */
    public fun run(program: GpuProgram, bindings: GpuBindings, groups: Int, rows: Int = 1)

    /**
     * Runs [program] on [bindings] in as many workgroups as [counts] holds when the GPU gets here: three 32-bit
     * integers, for x, y and z, [offset] bytes in. Work recorded earlier can set them, so the GPU decides by itself
     * what to do next, and nothing has to be read back.
     */
    public fun run(program: GpuProgram, bindings: GpuBindings, counts: GpuBuffer, offset: Long = 0)

    /** Copies [bytes] bytes from one buffer to another. Sizes and offsets are multiples of 4. */
    public fun copy(from: GpuBuffer, to: GpuBuffer, bytes: Long, fromOffset: Long = 0, toOffset: Long = 0)

    /**
     * Records [work], all of which does nothing anyway while the 32-bit integer [offset] bytes into [flag] is zero when
     * the GPU gets here. Where a GPU can be told to leave work out as a whole, it is.
     */
    public fun onlyIf(flag: GpuBuffer, offset: Long = 0, work: () -> Unit): Unit = work()

    /** Hands everything recorded to the GPU. The encoder is used up afterwards. */
    public fun submit()
}

/** How many workgroups of [size] cover [items] items. */
public fun groups(items: Int, size: Int = WORKGROUP): Int = (items + size - 1) / size

/** The workgroup size of the library's programs that handle one item per invocation. */
public const val WORKGROUP: Int = 64

/** Reads [count] floats of [buffer] and goes on when they have arrived. On a desktop something must [Gpu.poll] meanwhile. */
public suspend fun Gpu.floats(buffer: GpuBuffer, count: Int, offset: Long = 0): FloatArray =
    suspendCoroutine { waiting -> read(buffer, count, offset) { waiting.resume(it) } }

/** As [floats], for integers. */
public suspend fun Gpu.ints(buffer: GpuBuffer, count: Int, offset: Long = 0): IntArray =
    suspendCoroutine { waiting -> readInts(buffer, count, offset) { waiting.resume(it) } }
