package com.isycat.nedo.gpu

/**
 * A GPU whose own clock is read before and after every run of a program, so that each program's share of a time step
 * is known. The runs no longer overlap, so together they take a little longer than they do without.
 *
 * @param shown the GPU as the solver is to see it.
 */
internal abstract class ClockedGpu(shown: Gpu) : Gpu by shown {
    /** What the runs of one program cost: how many there were, how many of those had work, and their time, ns. */
    class Share(val name: String) {
        var runs = 0
        var worked = 0
        var time = 0.0
    }

    /** Whether times are being added up. */
    abstract var on: Boolean

    /** The programs that ran, the costliest first. */
    abstract suspend fun costs(): List<Share>

    protected companion object {
        /** A run shorter than this had nothing to do, ns. */
        const val IDLE: Double = 3000.0
    }
}

/** [gpu] with its clock read, seen by the solver as [shown], or null where nothing here reads its clock. */
internal expect fun clocked(gpu: Gpu, shown: Gpu = gpu): ClockedGpu?
