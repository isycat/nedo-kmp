@file:OptIn(ExperimentalForeignApi::class)

package com.isycat.nedo.c

import com.isycat.nedo.parcel.Parcel
import com.isycat.nedo.parcel.Unpacker
import kotlinx.cinterop.ByteVar
import kotlinx.cinterop.COpaquePointer
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.DoubleVar
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.IntVar
import kotlinx.cinterop.StableRef
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.asStableRef
import kotlinx.cinterop.convert
import kotlinx.cinterop.get
import kotlinx.cinterop.plus
import kotlinx.cinterop.reinterpret
import kotlinx.cinterop.set
import kotlinx.cinterop.usePinned
import platform.posix.memcpy

// What every function of the C interface shares.
//
// An exception must not leave the library, so each function that can fail takes a place to say so: [FAILURE_BYTES] bytes,
// which it leaves alone when all is well. Otherwise the first four become one of the numbers below, and the text after them,
// which ends with a zero, says what happened.

/** Whoever called was wrong: an IllegalArgumentException. */
private const val WRONG_ARGUMENT = 1

/** It can not be done as things stand: an IllegalStateException. */
private const val WRONG_STATE = 2

private const val OTHERWISE = 3

/** How long the place for a failure is. The JVM side knows the same number. */
private const val FAILURE_BYTES = 1024

/** What is written where a caller waits for an answer: it is there, or it never will be. */
internal const val ARRIVED = 1
internal const val FAILED = 2

/** Runs [work], and says in [failure] why it failed if it does. Then the function gives back [otherwise]. */
internal inline fun <T> guarded(failure: COpaquePointer?, otherwise: T, work: () -> T): T = try {
    work()
} catch (@Suppress("TooGenericExceptionCaught") thrown: Throwable) {
    say(thrown, checkNotNull(failure))
    otherwise
}

@PublishedApi
internal fun say(thrown: Throwable, failure: COpaquePointer) {
    failure.reinterpret<IntVar>()[0] = when (thrown) {
        is IllegalArgumentException -> WRONG_ARGUMENT
        is IllegalStateException -> WRONG_STATE
        else -> OTHERWISE
    }
    val said = if (thrown is IllegalArgumentException || thrown is IllegalStateException) thrown.message.orEmpty() else thrown.toString()
    val text = failure.reinterpret<ByteVar>() + Int.SIZE_BYTES
    copyText(said, checkNotNull(text), FAILURE_BYTES - Int.SIZE_BYTES)
}

/** Copies as much of [said] to [out] as [room] bytes hold, with a zero after it. */
internal fun copyText(said: String, out: CPointer<ByteVar>, room: Int) {
    val bytes = said.encodeToByteArray()
    val count = minOf(bytes.size, room - 1)
    for (at in 0 until count) out[at] = bytes[at]
    out[count] = 0
}

/** The pointer a caller keeps for [held], until [release]. */
internal fun handle(held: Any): COpaquePointer = StableRef.create(held).asCPointer()

/** What [handle] was given. */
internal inline fun <reified T : Any> COpaquePointer?.held(): T = checkNotNull(this) { "a handle is null" }.asStableRef<T>().get()

internal fun COpaquePointer?.release(): Unit = checkNotNull(this) { "a handle is null" }.asStableRef<Any>().dispose()

/** Opens the parcel of [wholeCount] and [numberCount] numbers. */
internal fun unpacker(whole: CPointer<IntVar>?, wholeCount: Int, numbers: CPointer<DoubleVar>?, numberCount: Int): Unpacker =
    Unpacker(Parcel(ints(whole, wholeCount), doubles(numbers, numberCount)))

internal fun ints(from: CPointer<IntVar>?, count: Int): IntArray = IntArray(count).also { out ->
    if (count > 0) out.usePinned { memcpy(it.addressOf(0), from, (Int.SIZE_BYTES.toLong() * count).convert()) }
}

internal fun doubles(from: CPointer<DoubleVar>?, count: Int): DoubleArray = DoubleArray(count).also { out ->
    if (count > 0) out.usePinned { memcpy(it.addressOf(0), from, (Double.SIZE_BYTES.toLong() * count).convert()) }
}

internal fun DoubleArray.copyTo(out: CPointer<DoubleVar>?) {
    if (isNotEmpty()) usePinned { memcpy(out, it.addressOf(0), (Double.SIZE_BYTES.toLong() * size).convert()) }
}
