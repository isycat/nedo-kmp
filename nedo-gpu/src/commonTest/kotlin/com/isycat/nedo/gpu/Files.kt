package com.isycat.nedo.gpu

import com.isycat.nedo.sim.OptimizerWeights
import com.isycat.nedo.weights.PublishedWeights

/** The weights a test was asked to use, in the file that `NEDO_WEIGHTS` names, or `published`, or else [usual]. */
internal fun weightsAsked(usual: () -> OptimizerWeights): OptimizerWeights = when (val name = asked("NEDO_WEIGHTS")) {
    null -> usual()
    "published" -> PublishedWeights.load()
    else -> OptimizerWeights.parse(bytesOf(name))
}

/** What the file at [path] holds: in a browser, what the server of the page has there. */
internal expect fun bytesOf(path: String): ByteArray

/** Writes [floats] to [path] as little-endian 4-byte numbers, nothing else. A browser has no files, and leaves it out. */
internal expect fun writeFloats(path: String, floats: FloatArray)
