package com.isycat.nedo.gpu

/** What the file at [path] holds: in a browser, what the server of the page has there. */
internal expect fun bytesOf(path: String): ByteArray

/** Writes [floats] to [path] as little-endian 4-byte numbers, nothing else. A browser has no files, and leaves it out. */
internal expect fun writeFloats(path: String, floats: FloatArray)
