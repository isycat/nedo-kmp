package com.isycat.nedo.weights

import com.isycat.nedo.sim.OptimizerWeights
import kotlin.io.encoding.Base64

/**
 * The weights the NeDO authors published on 5 December 2026 (`checkpoints/2026-12-05.pt`, Apache 2.0), carried inside
 * this module. They were trained for cloth of 5 to 25 N/m at a 1/300 s step.
 */
public object PublishedWeights {
    /** Reads the weights. Each call decodes them afresh, so keep the result. */
    public fun load(): OptimizerWeights {
        val parts = PublishedWeightsFile.base64.map { Base64.decode(it) }
        val file = ByteArray(parts.sumOf { it.size })
        var at = 0
        for (part in parts) {
            part.copyInto(file, at)
            at += part.size
        }
        return OptimizerWeights.parse(file)
    }
}
