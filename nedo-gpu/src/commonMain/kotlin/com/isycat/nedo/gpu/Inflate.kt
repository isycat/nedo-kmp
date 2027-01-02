package com.isycat.nedo.gpu

/**
 * Unpacks data compressed as zip files compress it (DEFLATE, RFC 1951). Costs O(the unpacked size).
 *
 * @param packed the file that holds the data, which starts at [start].
 * @param size how many bytes the data unpacks to.
 */
internal class Inflate(private val packed: ByteArray, start: Int, size: Int) {
    private val out = ByteArray(size)
    private var written = 0
    private var at = start
    private var held = 0
    private var bits = 0

    fun unpack(): ByteArray {
        var last = false
        while (!last) {
            last = take(1) == 1
            when (take(2)) {
                0 -> stored()
                1 -> block(fixedLengths, fixedDistances)
                2 -> dynamic()
                else -> error("the compressed data is damaged")
            }
        }
        check(written == out.size) { "the data unpacked to $written bytes, not ${out.size}" }
        return out
    }

    private fun take(count: Int): Int {
        while (bits < count) {
            held = held or ((packed[at++].toInt() and BYTE) shl bits)
            bits += BITS
        }
        val value = held and ((1 shl count) - 1)
        held = held ushr count
        bits -= count
        return value
    }

    private fun stored() {
        held = 0
        bits = 0
        val length = (packed[at].toInt() and BYTE) or ((packed[at + 1].toInt() and BYTE) shl BITS)
        at += STORED_HEADER
        packed.copyInto(out, written, at, at + length)
        written += length
        at += length
    }

    private fun dynamic() {
        val lengths = take(LENGTH_COUNT_BITS) + FIRST_LENGTH
        val distances = take(DISTANCE_COUNT_BITS) + 1
        val orders = take(ORDER_COUNT_BITS) + ORDER_BASE
        val orderLengths = IntArray(ORDER.size)
        for (i in 0 until orders) orderLengths[ORDER[i]] = take(ORDER_BITS)
        val order = Code(orderLengths)
        val all = IntArray(lengths + distances)
        var i = 0
        while (i < all.size) {
            val symbol = order.read()
            val (value, times) = when (symbol) {
                REPEAT_LAST -> all[i - 1] to take(2) + REPEAT_LAST_BASE
                ZEROS_SHORT -> 0 to take(ZEROS_SHORT_BITS) + REPEAT_LAST_BASE
                ZEROS_LONG -> 0 to take(ZEROS_LONG_BITS) + ZEROS_LONG_BASE
                else -> symbol to 1
            }
            repeat(times) { all[i++] = value }
        }
        block(Code(all.copyOf(lengths)), Code(all.copyOfRange(lengths, all.size)))
    }

    private fun block(literals: Code, distances: Code) {
        while (true) {
            val symbol = literals.read()
            if (symbol == END) return
            if (symbol < END) {
                out[written++] = symbol.toByte()
                continue
            }
            val length = LENGTH_BASE[symbol - FIRST_LENGTH] + take(LENGTH_EXTRA[symbol - FIRST_LENGTH])
            val code = distances.read()
            val from = written - (DISTANCE_BASE[code] + take(DISTANCE_EXTRA[code]))
            for (k in 0 until length) out[written + k] = out[from + k]
            written += length
        }
    }

    /** A prefix code given by the length in bits of each symbol's word, read a bit at a time. */
    private inner class Code(lengths: IntArray) {
        private val counts = IntArray(MAX_BITS + 1)
        private val symbols = IntArray(lengths.size)

        init {
            for (length in lengths) counts[length]++
            counts[0] = 0
            val offsets = IntArray(MAX_BITS + 1)
            for (length in 1..MAX_BITS) offsets[length] = offsets[length - 1] + counts[length - 1]
            for (symbol in lengths.indices) if (lengths[symbol] != 0) symbols[offsets[lengths[symbol]]++] = symbol
        }

        fun read(): Int {
            var code = 0
            var first = 0
            var index = 0
            for (length in 1..MAX_BITS) {
                code = code or take(1)
                val count = counts[length]
                if (code - count < first) return symbols[index + (code - first)]
                index += count
                first = (first + count) shl 1
                code = code shl 1
            }
            error("the compressed data is damaged")
        }
    }

    private val fixedLengths = Code(
        IntArray(FIXED_SYMBOLS) {
            if (it < 144) {
                8
            } else if (it < 256) {
                9
            } else if (it < 280) {
                7
            } else {
                8
            }
        },
    )
    private val fixedDistances = Code(IntArray(DISTANCE_SYMBOLS) { 5 })

    private companion object {
        const val BYTE = 0xff
        const val BITS = 8
        const val MAX_BITS = 15
        const val END = 256
        const val FIRST_LENGTH = 257
        const val STORED_HEADER = 4
        const val LENGTH_COUNT_BITS = 5
        const val DISTANCE_COUNT_BITS = 5
        const val ORDER_COUNT_BITS = 4
        const val ORDER_BASE = 4
        const val ORDER_BITS = 3
        const val REPEAT_LAST = 16
        const val ZEROS_SHORT = 17
        const val ZEROS_LONG = 18
        const val REPEAT_LAST_BASE = 3
        const val ZEROS_SHORT_BITS = 3
        const val ZEROS_LONG_BITS = 7
        const val ZEROS_LONG_BASE = 11
        const val FIXED_SYMBOLS = 288
        const val DISTANCE_SYMBOLS = 30
        val ORDER = intArrayOf(16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15)
        val LENGTH_BASE = intArrayOf(
            3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
        )
        val LENGTH_EXTRA = intArrayOf(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0)
        val DISTANCE_BASE = intArrayOf(
            1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
            8193, 12289, 16385, 24577,
        )
        val DISTANCE_EXTRA = intArrayOf(
            0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
        )
    }
}
