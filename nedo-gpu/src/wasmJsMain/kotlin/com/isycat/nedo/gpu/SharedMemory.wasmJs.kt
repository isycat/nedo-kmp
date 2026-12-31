package com.isycat.nedo.gpu

import kotlin.wasm.unsafe.Pointer
import kotlin.wasm.unsafe.UnsafeWasmMemoryApi
import kotlin.wasm.unsafe.wasmMemory
import kotlin.wasm.unsafe.withScopedMemoryAllocator

/** A `Uint8Array` of the page. A renderer reads it through [array]. */
public actual class SharedMemory actual constructor(bytes: Int) : AutoCloseable {
    public actual val bytes: Int = bytes

    /** The `Uint8Array`. It is the same one until the memory is closed. */
    public val array: JsAny

    init {
        require(bytes > 0 && bytes % Int.SIZE_BYTES == 0) { "$bytes bytes are not a multiple of four" }
        array = zeros(bytes)
    }

    @OptIn(UnsafeWasmMemoryApi::class)
    public actual fun scatter(words: IntArray, record: Int, stride: Int, offset: Int) {
        val count = words.size / record
        requireRecords(bytes, count, record, stride, offset)
        withScopedMemoryAllocator { memory ->
            val start = memory.allocate(count * record * Int.SIZE_BYTES)
            for (i in 0 until count * record) Pointer(start.address + (i * Int.SIZE_BYTES).toUInt()).storeInt(words[i])
            scatterFromHere(array, wasmMemory, start.address.toInt(), count, record, stride / Int.SIZE_BYTES, offset / Int.SIZE_BYTES)
        }
    }

    @OptIn(UnsafeWasmMemoryApi::class)
    public actual fun gather(count: Int, record: Int, stride: Int, offset: Int): IntArray {
        requireRecords(bytes, count, record, stride, offset)
        return withScopedMemoryAllocator { memory ->
            val start = memory.allocate(count * record * Int.SIZE_BYTES)
            gatherToHere(array, wasmMemory, start.address.toInt(), count, record, stride / Int.SIZE_BYTES, offset / Int.SIZE_BYTES)
            IntArray(count * record) { Pointer(start.address + (it * Int.SIZE_BYTES).toUInt()).loadInt() }
        }
    }

    /** The browser frees the array once nothing holds it. */
    actual override fun close(): Unit = Unit
}

private fun zeros(bytes: Int): JsAny = js("new Uint8Array(bytes)")

/** Copies [count] records of [record] numbers from this module's [memory] at [address] into [array], [stride] numbers apart. */
private fun scatterFromHere(array: JsAny, memory: JsAny, address: Int, count: Int, record: Int, stride: Int, offset: Int): Unit = js(
    """{
        const from = new Int32Array(memory.buffer, address >>> 0, count * record);
        const to = new Int32Array(array.buffer, array.byteOffset, array.byteLength >> 2);
        for (let r = 0; r < count; r++) for (let k = 0; k < record; k++) to[offset + r * stride + k] = from[r * record + k];
    }""",
)

private fun gatherToHere(array: JsAny, memory: JsAny, address: Int, count: Int, record: Int, stride: Int, offset: Int): Unit = js(
    """{
        const from = new Int32Array(array.buffer, array.byteOffset, array.byteLength >> 2);
        const to = new Int32Array(memory.buffer, address >>> 0, count * record);
        for (let r = 0; r < count; r++) for (let k = 0; k < record; k++) to[r * record + k] = from[offset + r * stride + k];
    }""",
)
