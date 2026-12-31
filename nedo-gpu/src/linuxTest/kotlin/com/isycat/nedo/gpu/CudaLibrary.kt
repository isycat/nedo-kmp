package com.isycat.nedo.gpu

import kotlinx.cinterop.COpaquePointer
import kotlinx.cinterop.toKString
import platform.posix.RTLD_NOW
import platform.posix.dlerror
import platform.posix.dlopen
import platform.posix.dlsym

internal actual val cudaLibrary: String = "tools/cuda/target/release/libnedo_cuda.so"

internal actual fun openLibrary(path: String): COpaquePointer =
    checkNotNull(dlopen(path, RTLD_NOW)) { "no CUDA library: ${dlerror()?.toKString()}" }

internal actual fun functionOf(library: COpaquePointer, name: String): COpaquePointer? = dlsym(library, name)
