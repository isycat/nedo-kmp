package com.isycat.nedo.gpu

import kotlinx.cinterop.COpaquePointer
import kotlinx.cinterop.reinterpret
import platform.windows.GetLastError
import platform.windows.GetProcAddress
import platform.windows.LoadLibraryW

internal actual val cudaLibrary: String = "tools/cuda/target/release/nedo_cuda.dll"

internal actual fun openLibrary(path: String): COpaquePointer =
    checkNotNull(LoadLibraryW(path.replace('/', '\\'))) { "no CUDA library at $path: Windows says ${GetLastError()}" }

internal actual fun functionOf(library: COpaquePointer, name: String): COpaquePointer? =
    GetProcAddress(library.reinterpret(), name)?.reinterpret()
