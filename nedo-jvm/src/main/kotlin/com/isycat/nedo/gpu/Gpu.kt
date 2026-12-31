package com.isycat.nedo.gpu

import java.lang.foreign.Arena
import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout.JAVA_INT
import kotlin.coroutines.Continuation
import kotlin.coroutines.EmptyCoroutineContext
import kotlin.coroutines.startCoroutine

/**
 * Opens the fastest GPU for computing, or with [onProcessor] the processor's stand-in for one. [done] is called with
 * it, or with null where there is nothing to compute with, before this returns.
 *
 * [onError] is told what WebGPU rejects while the device is used, from [Gpu.poll].
 */
public fun openGpu(onProcessor: Boolean = false, onError: (String) -> Unit, done: (Gpu?) -> Unit) {
    val address = native { Native.gpuOpen.invoke(if (onProcessor) 1 else 0, it) as MemorySegment }
    done(if (address == MemorySegment.NULL) null else OpenGpu(address, onError))
}

/**
 * A GPU the library computes on. The library opens its own device for this and shares it with nobody: a renderer beside
 * it has its own.
 *
 * Nothing here waits for the GPU. Work is handed over with [GpuEncoder.submit] and runs in the order given. What is read
 * back arrives later, from [poll].
 *
 * One thread at a time may use a GPU and what was made on it. Closing the GPU closes all of that too.
 */
public sealed interface Gpu : AutoCloseable {
    /** The graphics API and the device, such as "Vulkan (GeForce RTX 4080)". */
    public val name: String

    /** Whether the processor stands in for a GPU, as it does where there is none. */
    public val onProcessor: Boolean

    /** Records work to hand to the GPU together. */
    public fun encoder(): GpuEncoder

    /** Lets finished reads report back. With [wait] it first waits for the GPU to finish everything it was handed. */
    public fun poll(wait: Boolean = false)
}

/** Records work for the GPU. Nothing runs before [submit]. */
public sealed interface GpuEncoder {
    /** Hands everything recorded to the GPU. The encoder is used up afterwards. */
    public fun submit()
}

/**
 * Runs [work] that waits for this GPU's answers, such as a simulation on it, and returns what it made: the
 * calling thread waits for the GPU each time the work does. For command lines and tests. An application that
 * draws calls [Gpu.poll] once a frame instead, and lets the work go on between frames.
 *
 * @throws Throwable whatever [work] throws.
 */
public fun <T> Gpu.waitFor(work: suspend () -> T): T {
    var outcome: Result<T>? = null
    work.startCoroutine(Continuation(EmptyCoroutineContext) { outcome = it })
    while (true) {
        outcome?.let { return it.getOrThrow() }
        poll(wait = true)
    }
}

internal class OpenGpu(private val address: MemorySegment, private val onError: (String) -> Unit) : Gpu {
    /** What was made on this GPU and is not closed yet, oldest first. */
    val opened = LinkedHashSet<Handle>()
    private val asked = ArrayDeque<Asked>()
    private var open = true
    private val described = lending { arena ->
        val text = arena.allocate(TEXT_BYTES)
        val processor = native { Native.gpuName.invoke(address, text, TEXT_BYTES.toInt(), it) as Int }
        text.getString(0) to (processor != 0)
    }
    override val name: String get() = described.first
    override val onProcessor: Boolean get() = described.second

    val pointer: MemorySegment get() {
        check(open) { "the GPU is closed" }
        return address
    }

    override fun encoder(): GpuEncoder =
        OpenEncoder(Handle(this, "encoder", native { Native.encoderOpen.invoke(pointer, it) as MemorySegment }))

    /**
     * Makes a [call] whose answer a later poll writes to memory from [answers]. [done] reads the answer from there once it is
     * written. The call is also given where to write that the answer is there.
     */
    fun <M> ask(answers: Answers<M>, call: (M, MemorySegment) -> Unit, done: (M) -> Unit) {
        val answer = answers.take()
        call(answer.memory, answer.flag)
        asked.addLast(
            Asked(answer.flag) {
                done(answer.memory)
                answers.giveBack(answer)
            },
        )
    }

    override fun poll(wait: Boolean) {
        val errors = native { Native.gpuPoll.invoke(pointer, if (wait) 1 else 0, it) as Int }
        if (errors > 0) tell(errors)
        // Whoever is told may ask again, or poll.
        while (true) {
            val next = asked.firstOrNull { it.arrived } ?: return
            asked.remove(next)
            next.done()
        }
    }

    private fun tell(errors: Int): Unit = lending { arena ->
        val text = arena.allocate(TEXT_BYTES)
        repeat(errors) {
            native { Native.gpuError.invoke(pointer, text, TEXT_BYTES.toInt(), it) }
            onError(text.getString(0))
        }
    }

    override fun close() {
        if (!open) return
        try {
            poll(wait = true)
            // What was made last may work on what was made before it.
            opened.toList().asReversed().forEach { it.close() }
            poll(wait = true)
        } finally {
            open = false
            native { Native.gpuClose.invoke(address, it) }
            // Until here the library could still write to what was asked for.
            asked.clear()
        }
    }

    /** What was asked for. While this is known, so is the memory that is written to. */
    private class Asked(private val flag: MemorySegment, val done: () -> Unit) {
        val arrived: Boolean get() = flag.get(JAVA_INT, 0) != 0
    }

    private companion object {
        const val TEXT_BYTES = 16_384L
    }
}

/**
 * Memory for answers of one kind, which [make] lays out. It is used again for the next answer, since memory fresh from the
 * operating system costs more than the copy into it. It goes with the garbage in the end: any thread may poll, and
 * Java would have to stop them all to free it at once.
 */
internal class Answers<M>(private val make: (Arena) -> M) {
    private val free = ArrayDeque<Answer<M>>()

    fun take(): Answer<M> {
        val answer = free.removeLastOrNull() ?: Arena.ofAuto().let { Answer(make(it), it.allocate(JAVA_INT)) }
        answer.flag.set(JAVA_INT, 0, 0)
        return answer
    }

    fun giveBack(answer: Answer<M>): Unit = free.addLast(answer)

    class Answer<M>(val memory: M, val flag: MemorySegment)
}

internal class OpenEncoder(private val handle: Handle) : GpuEncoder {
    val pointer: MemorySegment get() = handle.pointer

    override fun submit() {
        val recorded = pointer
        handle.gone()
        native { Native.encoderSubmit.invoke(recorded, it) }
    }
}

internal val Gpu.opened: OpenGpu get() = when (this) {
    is OpenGpu -> this
}

internal val GpuEncoder.pointer: MemorySegment get() = when (this) {
    is OpenEncoder -> pointer
}
