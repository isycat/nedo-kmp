package com.isycat.nedo.gpu

/** Multiplies as matrix cores do, one invocation to an output, with every block's product added in [bits]. */
internal data class WithoutCores(private val bits: Int) : MatrixCores {
    override val sums: String = "f$bits"

    override fun product(from: Source, outputs: Int, inputs: Int, across: Int): String = """
    for (var slot = lane; slot < TILE * ${4 * outputs}u; slot += LANES) {
        let v = slot / QUARTER;
        let o = slot % QUARTER;
        var sum = vec4<$sums>();
        for (var i = 0u; i < ${inputs}u; i++) {
            let block = first + 64u * (o / 4u * ${across}u + i) + o % 4u;
            var product = vec4<f32>();
            for (var k = 0u; k < 16u; k++) {
                product += vec4<f32>(weights[block + 4u * k]) * f32(${from.at("v", "4u * i + k / 4u")}[k % 4u]);
            }
            sum = vec4<$sums>(vec4<f32>(sum) + product);
        }
        products[made(v, o)] = sum;
    }
"""
}

/** [gpu] as if it had no cores for multiplying matrices. */
internal class WithoutTheCores(gpu: Gpu) : Gpu by gpu {
    override val matrixCores: Set<Int> = emptySet()
    override val runsFused: Boolean = false
    override val multiplies: Set<Products> = emptySet()
}

/** [gpu] as if it knew no 16-bit floats, so that the network is worked in 32 bits throughout, as on the processor. */
internal class WithoutHalves(gpu: Gpu) : Gpu by gpu {
    override val halves: Boolean = false
    override val matrixCores: Set<Int> = emptySet()
    override val runsFused: Boolean = false
    override val multiplies: Set<Products> = emptySet()
}
