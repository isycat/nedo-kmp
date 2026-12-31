package com.isycat.nedo.gpu

import kotlin.wasm.unsafe.Pointer
import kotlin.wasm.unsafe.UnsafeWasmMemoryApi
import kotlin.wasm.unsafe.wasmMemory
import kotlin.wasm.unsafe.withScopedMemoryAllocator

@OptIn(UnsafeWasmMemoryApi::class)
internal actual fun bytesOf(path: String): ByteArray {
    val file = fetched(path) ?: error("$path can not be read")
    return withScopedMemoryAllocator { memory ->
        val size = sizeOf(file)
        val start = memory.allocate(size)
        copyToHere(file, wasmMemory, start.address.toInt())
        ByteArray(size) { Pointer(start.address + it.toUInt()).loadByte() }
    }
}

internal actual fun writeFloats(path: String, floats: FloatArray): Unit = Unit

/** The file at [path], waited for: a page may ask for text only that way, and in this character set each byte stays itself. */
private fun fetched(path: String): JsAny? = js(
    """{
        const request = new XMLHttpRequest();
        request.open('GET', path, false);
        request.overrideMimeType('text/plain; charset=x-user-defined');
        request.send();
        return request.status === 200 ? Uint8Array.from(request.responseText, letter => letter.charCodeAt(0) & 0xff) : null;
    }""",
)

private fun sizeOf(file: JsAny): Int = js("file.length")

private fun copyToHere(file: JsAny, memory: JsAny, address: Int): Unit = js("{ new Uint8Array(memory.buffer, address >>> 0).set(file); }")
