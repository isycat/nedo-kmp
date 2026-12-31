package com.isycat.nedo.gpu

import kotlinx.cinterop.COpaquePointer
import platform.posix.RTLD_LOCAL
import platform.posix.RTLD_NOW
import platform.posix.dlopen
import platform.posix.dlsym

internal actual fun vulkanEntry(): COpaquePointer? =
    dlopen("libvulkan.so.1", RTLD_NOW or RTLD_LOCAL)?.let { dlsym(it, "vkGetInstanceProcAddr") }
