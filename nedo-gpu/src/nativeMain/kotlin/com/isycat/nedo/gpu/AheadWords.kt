package com.isycat.nedo.gpu

import kotlin.io.encoding.Base64

/** The program's SPIR-V. Its entry point is `main`. */
internal fun Ahead.words(): IntArray {
    val text = when (this) {
        Ahead.ENCODE -> EncodeSpirv.base64
        Ahead.UPDATE -> UpdateSpirv.base64
    }
    val bytes = text.fold(ByteArray(0)) { all, part -> all + Base64.decode(part) }
    return IntArray(bytes.size / Int.SIZE_BYTES) { word ->
        (0 until Int.SIZE_BYTES).fold(0) { all, i -> all or (bytes[Int.SIZE_BYTES * word + i].toInt() and 0xff shl 8 * i) }
    }
}
