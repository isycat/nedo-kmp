package com.isycat.nedo.parcel

/**
 * What crosses between the JVM and the native library at once, such as a whole cloth model: all its whole numbers and all
 * its other numbers, in the order they were packed. Both sides are built from this same source, and unpack in the
 * order that was packed in, so nothing else has to say what is where.
 */
internal class Parcel(val whole: IntArray, val numbers: DoubleArray)

/** Fills a [Parcel]. */
internal class Packer {
    private var whole = IntArray(64)
    private var wholeCount = 0
    private var numbers = DoubleArray(64)
    private var numberCount = 0

    fun add(value: Int) {
        room(1, 0)
        whole[wholeCount++] = value
    }

    fun add(value: Double) {
        room(0, 1)
        numbers[numberCount++] = value
    }

    fun add(value: Boolean): Unit = add(if (value) 1 else 0)

    fun add(values: IntArray) {
        add(values.size)
        room(values.size, 0)
        values.copyInto(whole, wholeCount)
        wholeCount += values.size
    }

    fun add(values: DoubleArray) {
        add(values.size)
        room(0, values.size)
        values.copyInto(numbers, numberCount)
        numberCount += values.size
    }

    fun add(values: FloatArray): Unit = add(DoubleArray(values.size) { values[it].toDouble() })

    fun add(values: BooleanArray): Unit = add(IntArray(values.size) { if (values[it]) 1 else 0 })

    fun add(text: String): Unit = add(IntArray(text.length) { text[it].code })

    fun parcel(): Parcel = Parcel(whole.copyOf(wholeCount), numbers.copyOf(numberCount))

    private fun room(moreWhole: Int, moreNumbers: Int) {
        if (wholeCount + moreWhole > whole.size) whole = whole.copyOf(maxOf(2 * whole.size, wholeCount + moreWhole))
        if (numberCount + moreNumbers > numbers.size) numbers = numbers.copyOf(maxOf(2 * numbers.size, numberCount + moreNumbers))
    }
}

/** Takes out of a [Parcel] what a [Packer] put in, in the same order. */
internal class Unpacker(private val parcel: Parcel) {
    private var wholeAt = 0
    private var numberAt = 0

    fun int(): Int = parcel.whole[wholeAt++]

    fun double(): Double = parcel.numbers[numberAt++]

    fun boolean(): Boolean = int() != 0

    fun ints(): IntArray {
        val count = int()
        wholeAt += count
        return parcel.whole.copyOfRange(wholeAt - count, wholeAt)
    }

    fun doubles(): DoubleArray {
        val count = int()
        numberAt += count
        return parcel.numbers.copyOfRange(numberAt - count, numberAt)
    }

    fun floats(): FloatArray {
        val values = doubles()
        return FloatArray(values.size) { values[it].toFloat() }
    }

    fun booleans(): BooleanArray {
        val values = ints()
        return BooleanArray(values.size) { values[it] != 0 }
    }

    fun text(): String = ints().joinToString("") { it.toChar().toString() }
}
