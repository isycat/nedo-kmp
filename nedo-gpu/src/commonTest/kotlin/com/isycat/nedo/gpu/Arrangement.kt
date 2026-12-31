package com.isycat.nedo.gpu

/**
 * A way of working the network in one word, to be told apart in timings and asked for with `NEDO_NETWORK`:
 * `shares-32-3-8-f32` for [Shares], `staged-shares-64-3-8-f32` when a workgroup fetches its weights once for all, and
 * `bytes-` in front where the wide middle is worked in bytes, and
 * `cores-16-32` for [Together]. `fused` is [Fused], which the CUDA path alone can run.
 */
internal object Arrangement {
    private const val STAGED = "staged-"
    private const val BYTES = "bytes-"

    fun name(kind: NetworkKind): String = when (kind) {
        is Shares -> (if (kind.bytes) BYTES else "") + (if (kind.staged) STAGED else "") +
            "shares-${kind.tile}-${kind.blocks}-${kind.vertices}-${kind.sums}"
        is Together -> "cores-${kind.tile}-${kind.cores.sums.drop(1)}"
        is Fused -> "fused"
        is Registers -> "registers"
        else -> error("$kind has no name")
    }

    /** The arrangement whoever runs the tests asks for, or what suits [gpu]. */
    fun asked(width: Int, gpu: Gpu): NetworkKind = asked("NEDO_NETWORK")?.let(::named) ?: NetworkKind.of(width, gpu)

    /** The arrangement of that name. */
    fun named(name: String): NetworkKind = when (name) {
        "fused" -> Fused
        "registers" -> Registers
        else -> tiling(name)
    }

    private fun tiling(name: String): Tiling {
        val parts = name.removePrefix(BYTES).removePrefix(STAGED).split('-')
        val numbers = parts.mapNotNull { it.toIntOrNull() }
        return if (parts[0] == "cores") {
            Together(numbers[0], CooperativeMatrices(numbers[1], numbers[0]))
        } else {
            Shares(numbers[0], numbers[1], numbers[2], parts.last(), STAGED in name, name.startsWith(BYTES))
        }
    }
}
