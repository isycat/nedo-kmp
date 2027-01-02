package com.isycat.nedo.gpu

/**
 * What every card that CUDA runs the library on can do. The library chooses its programs by this, so it also decides which are
 * made ahead of time.
 */
internal abstract class CudaAbilities : Gpu {
    override val halves: Boolean = true
    override val addsFloats: Boolean = true
    override val runsFused: Boolean = true
    override val team: Int = 32
    override val buffersAtOnce: Int = 64
    override val leavesOut: Boolean = true
    override val workgroupMemory: Int = 48 * 1024
}
