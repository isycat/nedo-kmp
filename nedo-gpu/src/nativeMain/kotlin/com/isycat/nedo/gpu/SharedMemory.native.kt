package com.isycat.nedo.gpu

import kotlinx.cinterop.ByteVar
import kotlinx.cinterop.COpaquePointer
import kotlinx.cinterop.IntVar
import kotlinx.cinterop.allocArray
import kotlinx.cinterop.nativeHeap
import kotlinx.cinterop.plus
import kotlinx.cinterop.pointed
import kotlinx.cinterop.reinterpret
import kotlinx.cinterop.value
import platform.posix.memset

/** Memory from the C heap. A renderer reads it through [pointer]. */
public actual class SharedMemory actual constructor(bytes: Int) : AutoCloseable {
    public actual val bytes: Int = bytes
    private val start = nativeHeap.allocArray<ByteVar>(bytes)

    /** Where the memory starts. It stays there until the memory is closed. */
    public val pointer: COpaquePointer get() = start

    init {
        require(bytes > 0 && bytes % Int.SIZE_BYTES == 0) { "$bytes bytes are not a multiple of four" }
        memset(start, 0, bytes.toULong())
    }

    private fun number(at: Int): IntVar = checkNotNull(start + at).reinterpret<IntVar>().pointed

    public actual fun scatter(words: IntArray, record: Int, stride: Int, offset: Int) {
        val count = words.size / record
        requireRecords(bytes, count, record, stride, offset)
        for (r in 0 until count) {
            for (k in 0 until record) number(offset + r * stride + k * Int.SIZE_BYTES).value = words[r * record + k]
        }
    }

    public actual fun gather(count: Int, record: Int, stride: Int, offset: Int): IntArray {
        requireRecords(bytes, count, record, stride, offset)
        return IntArray(count * record) { number(offset + it / record * stride + it % record * Int.SIZE_BYTES).value }
    }

    actual override fun close(): Unit = nativeHeap.free(start.rawValue)
}
