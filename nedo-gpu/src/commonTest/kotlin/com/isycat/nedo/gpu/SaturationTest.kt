package com.isycat.nedo.gpu

import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.sim.Physics
import com.isycat.nedo.sim.SolverSettings
import com.isycat.nedo.weights.PublishedWeights
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

/** The numbers are those of an RTX 4080 and of the network's largest program there, as NVIDIA's tools tell them. */
class SaturationTest {
    private val card = card(checked = true)
    private val update = Footprint(registers = 175, shared = 24576, invocations = 64)

    private fun card(checked: Boolean) = Cores(76, 4, 65536, 101376, 32, 32, checked)

    @Test
    fun theLimitFollowsFromTheChipAndTheProgram() {
        assertEquals(9728, Saturation(card, update, 32).full, "two teams to a scheduler, which is where the card's time jumps")
        assertEquals(76 * 3 * 64, Saturation(card, Footprint(167, 24576, 128), 64).full, "three teams to a scheduler")
    }

    @Test
    fun whateverRunsOutFirstIsTheLimit() {
        assertEquals(2, card.holds(Footprint(250, 1024, 128)), "registers, in eights")
        assertEquals(1, card.holds(Footprint(16, 60000, 64)), "shared memory")
        assertEquals(16, card.holds(Footprint(16, 0, 64)), "teams")
    }

    @Test
    fun noNetworkIsAddedPastTheLimit() {
        val saturation = Saturation(card, update, 32)
        for ((vertices, networks) in listOf(1 to 304, 250 to 38, 1300 to 7, 2916 to 3, 4864 to 2, 4865 to 1, 9728 to 1, 23104 to 1)) {
            assertEquals(networks, saturation.networks(vertices), "$vertices vertices")
        }
        assertEquals(1, Saturation(card(checked = false), update, 32).networks(250), "a family that was never timed")
    }

    @Test
    fun aNetworkIsLimitedByItsLargestProgram(): GpuTestResult = gpuTest { gpu ->
        assertEquals(76 * 3 * 64, saturation(told(gpu, card))?.full)
        assertNull(saturation(Untold(gpu)), "nothing tells of the cores")
    }

    /** The large program holds 9,728 vertices in small workgroups on this card, and 14,592 in large ones. */
    @Test
    fun theWorkgroupsThatNeedTheFewestLoadsAreUsed(): GpuTestResult = gpuTest { gpu ->
        for (rows in listOf(1400, 4900, 7400)) {
            assertEquals(14592, saturation(told(gpu, card), rows)?.full, "$rows rows of two")
            assertEquals(14592, saturation(told(gpu, card(checked = false)), rows)?.full, "$rows, a family that was never timed")
        }
        // On a card where a core holds one large workgroup, and four small ones.
        val crowded = Told(gpu, card) { _, warps -> Footprint(if (warps == 2) 175 else 500, 24576, 32 * warps) }
        for ((rows, full) in listOf(2432 to 4864, 2440 to 9728, 7400 to 9728)) {
            assertEquals(full, saturation(crowded, rows)?.full, "$rows rows of two, where large ones take many registers")
        }
    }

    private fun told(gpu: Gpu, cores: Cores) = Told(gpu, cores) { entry, warps ->
        if (entry == "fused_update") Footprint(if (warps == 2) 175 else 167, 24576, 32 * warps) else Footprint(104, 18432, 32 * warps)
    }

    /** That of the network for a strip of cloth of two columns and [rows] rows. */
    private fun saturation(gpu: Gpu, rows: Int = 2): Saturation? {
        val rest = DoubleArray(6 * rows) { if (it % 3 == 1) 0.0 else 0.01 * if (it % 3 == 0) it / 3 % 2 else it / 6 }
        val faces = IntArray(6 * (rows - 1)) { 2 * (it / 6) + intArrayOf(0, 1, 2, 1, 3, 2)[it % 6] }
        val model = ClothModel.ofRestMesh(rest, faces)
        val solver = GpuSolver(gpu, model, Physics(), SolverSettings(), PublishedWeights.load(), rest, null, Fused)
        return solver.optimizer.saturation.also { solver.close() }
    }

    /** [gpu] as if it ran the programs written for CUDA, which it only takes note of. */
    private open class Untold(gpu: Gpu) : Gpu by gpu {
        protected class Program(val entry: String, val warps: Int) : GpuProgram

        private object Bindings : GpuBindings {
            override fun close() = Unit
        }

        override val runsFused: Boolean = true

        override fun program(label: String, code: String, entry: String, slots: List<Slot>): GpuProgram =
            Program(entry, WARPS.find(code)?.groupValues?.get(1)?.toInt() ?: 0)

        override fun bindings(program: GpuProgram, buffers: List<GpuBuffer>): GpuBindings = Bindings
    }

    /** As [Untold], with [cores] and the [footprints] of programs by their entry points. */
    private class Told(gpu: Gpu, override val cores: Cores, private val footprints: (String, Int) -> Footprint) :
        Untold(gpu),
        KnownCores {
        override fun footprint(program: GpuProgram): Footprint = (program as Program).let { footprints(it.entry, it.warps) }
    }

    private companion object {
        val WARPS = Regex("#define WARPS (\\d+)")
    }
}
