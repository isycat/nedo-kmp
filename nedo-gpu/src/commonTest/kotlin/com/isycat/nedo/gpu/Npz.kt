package com.isycat.nedo.gpu

/** A numpy array read from a file: its shape and its numbers in row order, as floats or as whole numbers. */
class NumpyArray(val shape: List<Int>, val floats: FloatArray?, val ints: IntArray?) {
    fun doubles(): DoubleArray = floats?.let { all -> DoubleArray(all.size) { all[it].toDouble() } }
        ?: checkNotNull(ints).let { all -> DoubleArray(all.size) { all[it].toDouble() } }

    fun whole(): IntArray = checkNotNull(ints) { "whole numbers were expected, not floats" }
}

/**
 * Reads the arrays of a numpy `.npz` file, stored or compressed: little-endian floats of 4 or 8 bytes and whole numbers of 4 or 8 bytes. Costs O(the file's size).
 */
object Npz {
    fun read(path: String): Map<String, NumpyArray> {
        val bytes = bytesOf(path)
        val end = (bytes.size - END_SIZE downTo 0).firstOrNull { int(bytes, it) == END_MARK }
            ?: error("$path is not a zip file")
        val entries = short(bytes, end + END_COUNT)
        var at = int(bytes, end + END_DIRECTORY)
        val arrays = LinkedHashMap<String, NumpyArray>()
        repeat(entries) {
            check(int(bytes, at) == ENTRY_MARK) { "$path has a damaged list of entries" }
            val method = short(bytes, at + ENTRY_METHOD)
            val nameLength = short(bytes, at + ENTRY_NAME_LENGTH)
            val extraLength = short(bytes, at + ENTRY_EXTRA_LENGTH)
            val name = bytes.decodeToString(at + ENTRY_SIZE, at + ENTRY_SIZE + nameLength)
            check(method == 0 || method == DEFLATED) { "$name in $path is packed in a way that is not read" }
            var local = int(bytes, at + ENTRY_LOCAL).toLong() and UNSIGNED
            if (local == UNSIGNED) local = long(bytes, wideOffset(bytes, at, nameLength, extraLength))
            val start = local.toInt()
            val data = start + LOCAL_SIZE + short(bytes, start + LOCAL_NAME_LENGTH) + short(bytes, start + LOCAL_EXTRA_LENGTH)
            val plain = int(bytes, at + ENTRY_PLAIN_SIZE)
            check(plain >= 0) { "$name in $path is too large" }
            arrays[name.removeSuffix(".npy")] =
                if (method == 0) array(bytes, data, name) else array(Inflate(bytes, data, plain).unpack(), 0, name)
            at += ENTRY_SIZE + nameLength + extraLength + short(bytes, at + ENTRY_COMMENT_LENGTH)
        }
        return arrays
    }

    /** Where the 64-bit offset of an entry's data is, in the extra field that holds what did not fit in 32 bits. */
    private fun wideOffset(bytes: ByteArray, entry: Int, nameLength: Int, extraLength: Int): Int {
        var at = entry + ENTRY_SIZE + nameLength
        val end = at + extraLength
        while (at < end && short(bytes, at) != WIDE_FIELD) at += FIELD_HEADER + short(bytes, at + 2)
        check(at < end) { "an entry's place is not given" }
        var skip = 0
        if (int(bytes, entry + ENTRY_PLAIN_SIZE) == -1) skip += LONG
        if (int(bytes, entry + ENTRY_PACKED_SIZE) == -1) skip += LONG
        return at + FIELD_HEADER + skip
    }

    private fun array(bytes: ByteArray, start: Int, name: String): NumpyArray {
        check(bytes[start + 1] == 'N'.code.toByte()) { "$name is not a numpy array" }
        val wide = bytes[start + VERSION_AT].toInt() >= 2
        val headerLength = if (wide) int(bytes, start + HEADER_LENGTH_AT) else short(bytes, start + HEADER_LENGTH_AT)
        val headerAt = start + HEADER_LENGTH_AT + if (wide) INT else 2
        val header = bytes.decodeToString(headerAt, headerAt + headerLength)
        check("'fortran_order': False" in header) { "$name is stored by columns" }
        val kind = header.substringAfter("'descr': '").substringBefore("'")
        val shape = header.substringAfter("'shape': (").substringBefore(")").split(',').mapNotNull { it.trim().toIntOrNull() }
        val count = shape.fold(1) { product, side -> product * side }
        val data = headerAt + headerLength
        return when (kind) {
            "<f4" -> NumpyArray(shape, FloatArray(count) { Float.fromBits(int(bytes, data + INT * it)) }, null)
            "<f8" -> NumpyArray(shape, FloatArray(count) { Double.fromBits(long(bytes, data + LONG * it)).toFloat() }, null)
            "<i4" -> NumpyArray(shape, null, IntArray(count) { int(bytes, data + INT * it) })
            "<i8" -> NumpyArray(shape, null, IntArray(count) { long(bytes, data + LONG * it).toInt() })
            else -> error("$name holds $kind, which is not read")
        }
    }

    private fun short(bytes: ByteArray, at: Int): Int = (bytes[at].toInt() and BYTE) or ((bytes[at + 1].toInt() and BYTE) shl BITS)

    private fun int(bytes: ByteArray, at: Int): Int = short(bytes, at) or (short(bytes, at + 2) shl 2 * BITS)

    private fun long(bytes: ByteArray, at: Int): Long =
        (int(bytes, at).toLong() and UNSIGNED) or (int(bytes, at + INT).toLong() shl INT * BITS)

    private const val BYTE = 0xff
    private const val BITS = 8
    private const val INT = 4
    private const val LONG = 8
    private const val UNSIGNED = 0xffffffffL
    private const val DEFLATED = 8
    private const val END_MARK = 0x06054b50
    private const val END_SIZE = 22
    private const val END_COUNT = 10
    private const val END_DIRECTORY = 16
    private const val ENTRY_MARK = 0x02014b50
    private const val ENTRY_METHOD = 10
    private const val ENTRY_PACKED_SIZE = 20
    private const val ENTRY_PLAIN_SIZE = 24
    private const val ENTRY_NAME_LENGTH = 28
    private const val ENTRY_EXTRA_LENGTH = 30
    private const val ENTRY_COMMENT_LENGTH = 32
    private const val ENTRY_LOCAL = 42
    private const val ENTRY_SIZE = 46
    private const val LOCAL_NAME_LENGTH = 26
    private const val LOCAL_EXTRA_LENGTH = 28
    private const val LOCAL_SIZE = 30
    private const val WIDE_FIELD = 1
    private const val FIELD_HEADER = 4
    private const val VERSION_AT = 6
    private const val HEADER_LENGTH_AT = 8
}
