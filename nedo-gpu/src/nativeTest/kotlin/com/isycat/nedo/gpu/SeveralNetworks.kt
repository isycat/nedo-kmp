package com.isycat.nedo.gpu

/**
 * [gpu] with everything that belongs to a network there [networks] times over, so that each program of [Fused] works all
 * of them in one launch, as rows of workgroups. What is the same for all, such as the cloth and its gradients, is there once.
 *
 * Every network has weights of its own, like the published ones but for [LIKE] of their biases and norms. The first of
 * them is number [first], and number [shown] is the one that is read back.
 *
 * @param oneSet whether they all read the same weights after all, to see what the traffic of weights costs.
 * @param near whether every vertex listens to itself alone, to see what reaching for others' states costs.
 * @param withoutCores whether the matrix cores are left out, to see what they cost. The proposals are then nonsense.
 */
internal class SeveralNetworks(
    private val gpu: Gpu,
    private val networks: Int,
    private val first: Int = 0,
    private val shown: Int = 0,
    private val oneSet: Boolean = false,
    private val near: Boolean = false,
    private val withoutCores: Boolean = false,
) : Gpu by gpu {
    private class Each(val all: GpuBuffer, override val bytes: Long, val scaled: Boolean) : GpuBuffer by all

    private class Later(val label: String, val code: String, val entry: String, val slots: List<Slot>) : GpuProgram {
        lateinit var made: GpuProgram
    }

    private var padded = 0

    override fun buffer(label: String, bytes: Long, uniform: Boolean): GpuBuffer {
        if (label == "inverse degrees") padded = (bytes / Float.SIZE_BYTES).toInt()
        val once = label in ONCE || (oneSet && label in WEIGHTS)
        return if (once) {
            gpu.buffer(label, bytes, uniform)
        } else {
            Each(
                gpu.buffer(label, networks * bytes, uniform),
                bytes,
                label == WEIGHTS.last(),
            )
        }
    }

    override fun write(buffer: GpuBuffer, data: FloatArray, count: Int, offset: Long) {
        if (buffer !is Each) return gpu.write(buffer, data, count, offset)
        repeat(networks) { k ->
            val own = if (buffer.scaled) FloatArray(count) { data[it] * (1 + LIKE * (first + k)) } else data
            gpu.write(buffer.all, own, count, k * buffer.bytes + offset)
        }
    }

    override fun write(buffer: GpuBuffer, data: IntArray, count: Int, offset: Long) {
        if (buffer is Each) return repeat(networks) { gpu.write(buffer.all, data, count, it * buffer.bytes + offset) }
        // The neighbours are the one buffer made before the degrees that is longer than them.
        val alone = near && padded > 0 && count >= padded && count % padded == 0
        gpu.write(buffer, if (alone) IntArray(count) { if (data[it] == padded) padded else it % padded } else data, count, offset)
    }

    override fun program(label: String, code: String, entry: String, slots: List<Slot>): GpuProgram = Later(label, code, entry, slots)

    override fun bindings(program: GpuProgram, buffers: List<GpuBuffer>): GpuBindings {
        program as Later
        val each = buffers.indices.filter { buffers[it] is Each }.sumOf { 1 shl it }
        val cores = if (withoutCores) "$WITHOUT_CORES\n" else ""
        program.made = gpu.program(program.label, "${program.code}#define NETWORKS_EACH $each\n$cores", program.entry, program.slots)
        return gpu.bindings(program.made, buffers.map { (it as? Each)?.all ?: it })
    }

    override fun encoder(): GpuEncoder = Encoder(gpu.encoder())

    private inner class Encoder(private val encoder: GpuEncoder) : GpuEncoder by encoder {
        override fun run(program: GpuProgram, bindings: GpuBindings, groups: Int, rows: Int) =
            encoder.run((program as Later).made, bindings, groups, networks)
    }

    override fun read(buffer: GpuBuffer, count: Int, offset: Long, done: (FloatArray) -> Unit) =
        if (buffer is Each) gpu.read(buffer.all, count, shown * buffer.bytes + offset, done) else gpu.read(buffer, count, offset, done)

    companion object {
        /** What tells the library's way to a card in tests to take the matrix cores out of a program. */
        const val WITHOUT_CORES = "#define WITHOUT_CORES"
        private const val LIKE = 0.01f
        private val WEIGHTS = listOf("weight tiles", "network numbers")
        private val ONCE = setOf("scene", "control", "gradient", "pinned", "neighbours", "most neighbours", "inverse degrees")
    }
}
