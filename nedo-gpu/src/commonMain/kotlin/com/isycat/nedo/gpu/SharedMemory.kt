package com.isycat.nedo.gpu

/**
 * Memory outside the GPU that the library fills and a renderer reads without copying it first: a renderer's vertex
 * buffer as the app hands it over. Each platform's own class says how the app gets at it. It is [bytes] long, a
 * multiple of four, starts out as zeros, and is freed by closing it.
 */
public expect class SharedMemory(bytes: Int) : AutoCloseable {
    public val bytes: Int

    /**
     * Writes [words] as records of [record] 32-bit numbers each: one record every [stride] bytes, the first of them
     * [offset] bytes in. Stride and offset are multiples of four.
     */
    public fun scatter(words: IntArray, record: Int, stride: Int, offset: Int = 0)

    /** Reads [count] records back, as [scatter] wrote them. */
    public fun gather(count: Int, record: Int, stride: Int, offset: Int = 0): IntArray

    override fun close()
}

/** Checks that [count] records of [record] numbers, one every [stride] bytes from [offset], lie within [bytes]. */
internal fun requireRecords(bytes: Int, count: Int, record: Int, stride: Int, offset: Int) {
    require(stride % Int.SIZE_BYTES == 0 && offset % Int.SIZE_BYTES == 0 && offset >= 0) {
        "a stride of $stride and an offset of $offset bytes are not both multiples of four"
    }
    require(record >= 1 && record * Int.SIZE_BYTES <= stride) { "records of $record numbers do not fit a stride of $stride bytes" }
    require(count == 0 || offset + (count - 1).toLong() * stride + record * Int.SIZE_BYTES <= bytes) {
        "$count records every $stride bytes from $offset reach past the end of $bytes bytes"
    }
}
