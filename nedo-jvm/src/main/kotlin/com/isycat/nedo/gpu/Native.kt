package com.isycat.nedo.gpu

import com.isycat.nedo.parcel.Parcel
import java.lang.foreign.Arena
import java.lang.foreign.FunctionDescriptor
import java.lang.foreign.Linker
import java.lang.foreign.MemoryLayout
import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout.ADDRESS
import java.lang.foreign.ValueLayout.JAVA_DOUBLE
import java.lang.foreign.ValueLayout.JAVA_INT
import java.lang.invoke.MethodHandle

/** The functions of the native library, which the module nedo-native describes, called through Java's foreign function interface. */
internal object Native {
    private val linker = Linker.nativeLinker()
    private val library = NativeLibrary.open()

    val gpuOpen = pointer("nedo_gpu_open", JAVA_INT)
    val gpuName = number("nedo_gpu_name", ADDRESS, ADDRESS, JAVA_INT)
    val gpuPoll = number("nedo_gpu_poll", ADDRESS, JAVA_INT)
    val gpuError = nothing("nedo_gpu_error", ADDRESS, ADDRESS, JAVA_INT)
    val gpuClose = nothing("nedo_gpu_close", ADDRESS)
    val encoderOpen = pointer("nedo_encoder_open", ADDRESS)
    val encoderSubmit = nothing("nedo_encoder_submit", ADDRESS)
    val release = nothing("nedo_release", ADDRESS)
    val simulatorOpen = pointer("nedo_simulator_open", ADDRESS, JAVA_INT, ADDRESS, JAVA_INT, ADDRESS, JAVA_INT)
    val simulationOpen = pointer("nedo_simulation_open", ADDRESS, ADDRESS, JAVA_INT, ADDRESS, JAVA_INT)
    val simulationAdvance = nothing("nedo_simulation_advance", ADDRESS, ADDRESS)
    val simulationStanding = nothing("nedo_simulation_standing", ADDRESS, ADDRESS, ADDRESS, ADDRESS, ADDRESS)
    val solverOpen = pointer("nedo_solver_open", ADDRESS, ADDRESS, JAVA_INT, ADDRESS, JAVA_INT)
    val solverStep = nothing("nedo_solver_step", ADDRESS, ADDRESS)
    val solverRest = nothing("nedo_solver_rest", ADDRESS, ADDRESS)
    val solverSet = nothing("nedo_solver_set", ADDRESS, ADDRESS, JAVA_INT, ADDRESS, JAVA_INT)
    val solverSetPairStiffness = nothing("nedo_solver_set_pair_stiffness", ADDRESS, JAVA_DOUBLE)
    val solverMoveCollider = nothing("nedo_solver_move_collider", ADDRESS, ADDRESS, ADDRESS)
    val solverSetVelocity = nothing("nedo_solver_set_velocity", ADDRESS, ADDRESS)
    val solverPin = nothing("nedo_solver_pin", ADDRESS, ADDRESS)
    val solverRead = nothing("nedo_solver_read", ADDRESS, ADDRESS, ADDRESS)
    val solverReadRest = nothing("nedo_solver_read_rest", ADDRESS, ADDRESS, ADDRESS, ADDRESS)
    val solverSearched = nothing("nedo_solver_searched", ADDRESS, ADDRESS, ADDRESS, JAVA_INT, ADDRESS)
    val viewOpen = pointer("nedo_view_open", ADDRESS, ADDRESS, ADDRESS, ADDRESS, ADDRESS, JAVA_INT)
    val viewVertices = pointer("nedo_view_vertices", ADDRESS)
    val viewShow = nothing("nedo_view_show", ADDRESS, JAVA_DOUBLE, JAVA_DOUBLE, ADDRESS)

    // Every function takes one more pointer at the end, to where it says why it failed.

    private fun pointer(name: String, vararg takes: MemoryLayout) = function(name, FunctionDescriptor.of(ADDRESS), takes)

    private fun number(name: String, vararg takes: MemoryLayout) = function(name, FunctionDescriptor.of(JAVA_INT), takes)

    private fun nothing(name: String, vararg takes: MemoryLayout) = function(name, FunctionDescriptor.ofVoid(), takes)

    private fun function(name: String, gives: FunctionDescriptor, takes: Array<out MemoryLayout>): MethodHandle {
        val address = library.find(name).orElseThrow { UnsatisfiedLinkError("the native library has no $name") }
        val descriptor = takes.fold(gives) { before, next -> before.appendArgumentLayouts(next) }.appendArgumentLayouts(ADDRESS)
        return linker.downcallHandle(address, descriptor)
    }
}

/** How long the place is where a function says why it failed: a number for the kind of failure, and then text. */
private const val FAILURE_BYTES = 1024L
private const val WRONG_ARGUMENT = 1
private const val WRONG_STATE = 2

private val failures = ThreadLocal.withInitial { Arena.ofAuto().allocate(FAILURE_BYTES, Int.SIZE_BYTES.toLong()) }

/**
 * Makes a [call] to the native library, giving it the place for a failure.
 *
 * @throws IllegalArgumentException and
 * @throws IllegalStateException where the library threw them.
 */
internal inline fun <T> native(call: (MemorySegment) -> T): T {
    val failure = failures.get()
    failure.set(JAVA_INT, 0, 0)
    val result = call(failure)
    if (failure.get(JAVA_INT, 0) != 0) fail(failure)
    return result
}

private fun fail(failure: MemorySegment): Nothing {
    val said = failure.getString(Int.SIZE_BYTES.toLong())
    throw when (failure.get(JAVA_INT, 0)) {
        WRONG_ARGUMENT -> IllegalArgumentException(said)
        WRONG_STATE -> IllegalStateException(said)
        else -> RuntimeException("nedo's native library failed: $said")
    }
}

/** A [Parcel] where native code can read it, for as long as [arena] is open. */
internal class Sent(parcel: Parcel, arena: Arena) {
    val whole: MemorySegment = arena.copyOf(parcel.whole)
    val wholeCount: Int = parcel.whole.size
    val numbers: MemorySegment = arena.copyOf(parcel.numbers)
    val numberCount: Int = parcel.numbers.size
}

/** Lends [use] memory for one call. */
internal inline fun <T> lending(use: (Arena) -> T): T = Arena.ofConfined().use(use)

internal fun Arena.doubles(count: Int): MemorySegment = allocate(JAVA_DOUBLE, count.toLong())

internal fun Arena.copyOf(values: DoubleArray): MemorySegment = copyOf(MemorySegment.ofArray(values))

internal fun Arena.copyOf(values: FloatArray): MemorySegment = copyOf(MemorySegment.ofArray(values))

internal fun Arena.copyOf(values: IntArray): MemorySegment = copyOf(MemorySegment.ofArray(values))

private fun Arena.copyOf(heap: MemorySegment): MemorySegment = allocate(heap.byteSize(), Double.SIZE_BYTES.toLong()).copyFrom(heap)

internal fun MemorySegment.toDoubles(): DoubleArray = toArray(JAVA_DOUBLE)

/**
 * What the native library holds for an object of this module, closed once, and with the GPU at the latest. [before] is
 * called just before that.
 */
internal class Handle(
    private val gpu: OpenGpu,
    private val what: String,
    private val address: MemorySegment,
    private val before: () -> Unit = {},
) : AutoCloseable {
    private var open = true

    init {
        gpu.opened.add(this)
    }

    val pointer: MemorySegment get() {
        check(open) { "the $what is closed" }
        return address
    }

    /** Notes that the native library has let go of it by itself. */
    fun gone() {
        open = false
        gpu.opened.remove(this)
    }

    override fun close() {
        if (!open) return
        before()
        gone()
        native { Native.release.invoke(address, it) }
    }
}
