package com.isycat.nedo.gpu

import kotlinx.cinterop.COpaquePointer
import platform.posix.RTLD_LOCAL
import platform.posix.RTLD_NOW
import platform.posix.dlopen
import platform.posix.dlsym

internal actual val cudaDriver: String = "libcuda.so.1"

internal actual fun functionsOf(name: String): ((String) -> COpaquePointer?)? =
    dlopen(name, RTLD_NOW or RTLD_LOCAL)?.let { library -> { dlsym(library, it) } }
