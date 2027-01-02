package com.isycat.nedo.gpu

import kotlinx.cinterop.COpaquePointer
import kotlinx.cinterop.reinterpret
import platform.windows.GetProcAddress
import platform.windows.LoadLibraryW

internal actual val cudaDriver: String = "nvcuda.dll"

internal actual fun functionsOf(name: String): ((String) -> COpaquePointer?)? =
    LoadLibraryW(name.replace('/', '\\'))?.let { library -> { GetProcAddress(library, it)?.reinterpret() } }
