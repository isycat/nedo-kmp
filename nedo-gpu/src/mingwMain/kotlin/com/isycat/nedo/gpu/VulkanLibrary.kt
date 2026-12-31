package com.isycat.nedo.gpu

import kotlinx.cinterop.COpaquePointer
import kotlinx.cinterop.reinterpret
import platform.windows.GetProcAddress
import platform.windows.LoadLibraryW

internal actual fun vulkanEntry(): COpaquePointer? =
    LoadLibraryW("vulkan-1.dll")?.let { GetProcAddress(it, "vkGetInstanceProcAddr") }?.reinterpret()
