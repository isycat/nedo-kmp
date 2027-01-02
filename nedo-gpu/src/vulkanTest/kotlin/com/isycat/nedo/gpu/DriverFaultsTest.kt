package com.isycat.nedo.gpu

import com.isycat.nedo.gpu.vulkan.VK_DRIVER_ID_AMD_PROPRIETARY
import com.isycat.nedo.gpu.vulkan.VK_DRIVER_ID_MESA_RADV
import kotlin.test.Test
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class DriverFaultsTest {
    private fun amd(build: UInt) = (2u shl 22) or build

    @Test
    fun onlyAmdsOwnDriverBeforeItsRepairCrashes() {
        assertTrue(crashesOnMatrices(VK_DRIVER_ID_AMD_PROPRIETARY, amd(423u)))
        assertFalse(crashesOnMatrices(VK_DRIVER_ID_AMD_PROPRIETARY, amd(424u)))
        assertFalse(crashesOnMatrices(VK_DRIVER_ID_MESA_RADV, amd(1u)))
    }
}
