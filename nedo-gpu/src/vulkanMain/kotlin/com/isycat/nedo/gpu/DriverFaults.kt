package com.isycat.nedo.gpu

import com.isycat.nedo.gpu.vulkan.VK_DRIVER_ID_AMD_PROPRIETARY
import com.isycat.nedo.gpu.vulkan.VkDriverId

/**
 * Whether a device's driver crashes while it compiles programs for matrix cores: AMD's own, for Windows, before 2.0.424, which came with
 * Adrenalin 26.12.1. The crash ends the whole process, so that nothing can be tried. Without those programs the library runs as on a
 * device that has no matrix cores.
 *
 * @param version as AMD packs it: the first number in the highest ten bits, the last one in the others.
 */
internal fun crashesOnMatrices(driver: VkDriverId, version: UInt): Boolean = driver == VK_DRIVER_ID_AMD_PROPRIETARY && version < AMD_MENDED

private val AMD_MENDED = (2u shl 22) or 424u
