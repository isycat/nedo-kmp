package com.isycat.nedo.gpu

import kotlinx.cinterop.COpaquePointer
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.IntVar
import kotlinx.cinterop.pointed
import kotlinx.cinterop.staticCFunction
import kotlinx.cinterop.value
import kotlin.test.Test
import kotlin.test.assertEquals

/** What the library asks NVIDIA's driver about a card, with a driver that knows an RTX 4080 and nothing else. */
class CudaCardTest {
    @Test
    fun theDriverTellsWhatACoreHolds() {
        val nothing: COpaquePointer = staticCFunction<Int> { 0 }
        val attribute: COpaquePointer = staticCFunction { value: CPointer<IntVar>, attribute: Int, _: Int ->
            // The numbers of CUdevice_attribute: lanes, registers, cores, version, shared memory.
            val known = mapOf(10 to 32, 12 to 65536, 16 to 76, 75 to 8, 76 to 9, 97 to 101376)
            value.pointed.value = known[attribute] ?: 0
            if (attribute in known) 0 else 1
        }
        val cores = CudaCard.first(CudaCalls { if (it == "cuDeviceGetAttribute") attribute else nothing }).cores
        assertEquals(listOf(76, 32, 65536, 101376), listOf(cores.count, cores.lanes, cores.registers, cores.shared))
        assertEquals(3, Saturation(cores, Footprint(175, 24576, 64), 32).networks(2916))
    }
}
