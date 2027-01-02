package com.isycat.nedo.gpu

import kotlin.io.encoding.Base64

/** The program's SPIR-V. Its entry point is `main`. */
internal fun Ahead.words(): IntArray = spirv(
    when (this) {
        Ahead.ENCODE, Ahead.UPDATE -> error("only tests have $this")
        Ahead.ENCODE_ANY_MAKER -> EncodeAnyMakerSpirv.base64
        Ahead.UPDATE_ANY_MAKER -> UpdateAnyMakerSpirv.base64
        Ahead.ENCODE_PLAIN_16 -> EncodePlain16Spirv.base64
        Ahead.UPDATE_PLAIN_16 -> UpdatePlain16Spirv.base64
        Ahead.ENCODE_PLAIN_8 -> EncodePlain8Spirv.base64
        Ahead.UPDATE_PLAIN_8 -> UpdatePlain8Spirv.base64
    },
)

/** The words of a program embedded as [text]. */
internal fun spirv(text: Array<String>): IntArray {
    val bytes = text.fold(ByteArray(0)) { all, part -> all + Base64.decode(part) }
    return IntArray(bytes.size / Int.SIZE_BYTES) { word ->
        (0 until Int.SIZE_BYTES).fold(0) { all, i -> all or (bytes[Int.SIZE_BYTES * word + i].toInt() and 0xff shl 8 * i) }
    }
}
