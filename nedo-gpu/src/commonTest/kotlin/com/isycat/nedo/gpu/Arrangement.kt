package com.isycat.nedo.gpu

/**
 * A way of working the network in one word, to be told apart in timings and asked for with `NEDO_NETWORK`:
 * `shares-32-3-8-f32` for [Shares], `staged-shares-64-3-8-f32` when a workgroup fetches its weights once for all, and
 * `bytes-` in front where the wide middle is worked in bytes, and
 * `cores-16-32` for [Together]. `matrix-any-maker`, `matrix-plain-16` and `matrix-plain-8` are [MatrixPrograms], and so is `registers`, for NVIDIA
 * only, which only tests run, with `NEDO_GPU=rtx`. `fused` is [Fused], which the CUDA path alone can run, and
 * `fused-2` and `fused-4` are [FusedBy].
 */
internal object Arrangement {
    private const val STAGED = "staged-"
    private const val BYTES = "bytes-"
    private const val MATRIX = "matrix-"
    private const val FUSED = "fused-"

    fun name(kind: NetworkKind): String = when (kind) {
        is Shares -> (if (kind.bytes) BYTES else "") + (if (kind.staged) STAGED else "") +
            "shares-${kind.tile}-${kind.blocks}-${kind.vertices}-${kind.sums}"
        is Together -> "cores-${kind.tile}-${kind.cores.sums.drop(1)}"
        is Fused -> "fused"
        is FusedBy -> "$FUSED${kind.warps}"
        is MatrixPrograms -> if (kind.products ==
            Products.NVIDIA
        ) {
            "registers"
        } else {
            MATRIX + kind.products.name.lowercase().replace('_', '-')
        }
        else -> error("$kind has no name")
    }

    /** The arrangement whoever runs the tests asks for, or what suits [gpu]. */
    fun asked(width: Int, gpu: Gpu): NetworkKind = asked("NEDO_NETWORK")?.let(::named) ?: NetworkKind.of(width, gpu)

    /** The arrangement of that name. */
    fun named(name: String): NetworkKind = when (name) {
        "fused" -> Fused
        "${FUSED}2", "${FUSED}4" -> FusedBy(name.removePrefix(FUSED).toInt())
        "registers" -> MatrixPrograms(Products.NVIDIA)
        else -> Products.entries.firstOrNull { MATRIX + it.name.lowercase().replace('_', '-') == name }?.let(::MatrixPrograms)
            ?: tiling(name)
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
