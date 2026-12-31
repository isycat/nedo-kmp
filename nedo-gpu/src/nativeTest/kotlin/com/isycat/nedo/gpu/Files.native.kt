package com.isycat.nedo.gpu

import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.usePinned
import platform.posix.SEEK_END
import platform.posix.SEEK_SET
import platform.posix.fclose
import platform.posix.fopen
import platform.posix.fread
import platform.posix.fseek
import platform.posix.ftell
import platform.posix.fwrite

@OptIn(ExperimentalForeignApi::class)
internal actual fun bytesOf(path: String): ByteArray {
    val file = fopen(path, "rb") ?: error("$path can not be opened")
    fseek(file, 0, SEEK_END)
    val size = ftell(file).toInt()
    fseek(file, 0, SEEK_SET)
    val bytes = ByteArray(size)
    if (size > 0) bytes.usePinned { fread(it.addressOf(0), 1u, size.toULong(), file) }
    fclose(file)
    return bytes
}

@OptIn(ExperimentalForeignApi::class)
internal actual fun writeFloats(path: String, floats: FloatArray) {
    val file = fopen(path, "wb") ?: error("$path can not be written")
    if (floats.isNotEmpty()) floats.usePinned { fwrite(it.addressOf(0), Float.SIZE_BYTES.toULong(), floats.size.toULong(), file) }
    fclose(file)
}
