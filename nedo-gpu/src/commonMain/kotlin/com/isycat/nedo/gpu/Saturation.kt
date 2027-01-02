package com.isycat.nedo.gpu

// ====================================================================================================================
// TODO - EVERY GPU BELOW WORKS ONE NETWORK AT A TIME UNTIL ITS LIMIT IS KNOWN
// ====================================================================================================================
// Only CUDA calculates a limit so far. What is missing for the others, and where the numbers can come from. None of it is to
// be timed on a user's machine: heat, other programs and power saving would all change the answer.
//
// [ ] CHROME AND EVERY OTHER BROWSER. WebGPU tells no core count, no registers and no shared memory of a core, and
//     GPUAdapterInfo.device and .description may be empty. Left: a deliberately low limit for each `vendor` and
//     `architecture`, from cards measured here. Chrome also checks what programs do, so its programs take more registers.
// [ ] MATRIX CORES IN CHROME: Dawn has an experimental feature, "chromium-experimental-subgroup-matrix", with
//     `enable chromium_experimental_subgroup_matrix` in WGSL. It works through Vulkan and Metal but not Direct3D, so not in Chrome on
//     Windows by default, and seems to need a developer flag. Use it where the browser offers it, and stay with today's programs
//     elsewhere. On Metal its matrices are 8 by 8, in 16-bit or 32-bit floats, which a Metal backend of our own would need too.
// [ ] NVIDIA FAMILIES OTHER THAN ADA (RTX 30, RTX 50): calculated, but never compared with a timing. See CudaCard.CHECKED.
// [ ] NVIDIA THROUGH VULKAN (RTX 20, old drivers): VK_NV_shader_sm_builtins has shaderSMCount and shaderWarpsPerSM.
// [ ] AMD: VK_AMD_shader_core_properties2 has activeComputeUnitCount, VK_AMD_shader_core_properties has simdPerComputeUnit,
//     wavefrontsPerSimd, vgprsPerSimd and vgprAllocationGranularity. Mesa has both. AMD's Windows driver is not checked.
// [ ] INTEL: no Vulkan extension tells it. Level Zero does, in zeDeviceGetProperties: numSlices, numSubslicesPerSlice,
//     numEUsPerSubslice and numThreadsPerEU. Is its library there wherever the graphics driver is? Otherwise a table by device ID.
// [ ] MACS: the I/O Registry has `gpu-core-count` on the GPU's entry, found with IORegistryEntryIDMatching(registryID). Apple tells
//     nothing of registers, so what a core holds has to be measured here once for each family.
// [ ] IPADS, ANDROID TABLETS AND PHONES: no source found yet. Arm's GPUs have VK_ARM_shader_core_builtins.
// [ ] GPUS THAT SHARE THE PROCESSOR'S MEMORY (most laptops): memory traffic may be the limit long before the cores are.
// [ ] WHAT A PROGRAM TAKES, outside CUDA: VK_KHR_pipeline_executable_properties tells it once the driver has made the program, under
//     names that differ from driver to driver.
// [ ] WIDER NETWORKS: a program for one is another program, so it has its own Footprint. Matrix cores may then be the limit, which
//     this leaves out: at 96 wide they are not.
// [ ] DRIVERS THAT LACK A QUERY: one network, as now.
// [ ] THE SAFETY NET: compare the GPU's own clock for real steps with what was expected, and lower the limit where even the fastest
//     of many steps is slower.
// [ ] FIXED NUMBERS THAT CAME FROM ONE CARD OR FROM THE REFERENCE, and should follow from the GPU as Fused's workgroups do:
//     - Tiling.shares (Vulkan, WebGPU, Chrome): never 64 vertices to a workgroup, as that was slower on an L4 and an RTX 4080. Apple's,
//       AMD's and Intel's cores hold other amounts. Needs registers and shared memory of a core.
//     - Together.all: the widest tile that fits comes first, from the reference and an L4.
//     - MatrixPrograms.TILE: 64 vertices for cloth of every size. There is no program of another size to choose yet.
//     - NetworkTrial: times the ways to work the network on the user's own GPU, at the first cloth. To go once the above is known.
//     - Shares.GAP and Together.GAP: laid out for the 32 banks of memory of NVIDIA's cores.
//     - GpuSearch.STRIDERS: 1,024 workgroups take turns at the pairs, whatever the GPU. CUDA launches as many as its cores hold.
//     - CudaGpu.LANES_AT_ONCE: 1,536 invocations to a core for that, the reference's number and not the program's footprint.
//     - GpuOptimizer.PARTS and LEAST_RUN, GpuNetwork.FINISHED, and LEAST_ROWS, MOST_PARTS and FINISHED_ROWS in Fused: how the small
//       programs are shared out. They take little of the time.
// [ ] NOTHING WORKS SEVERAL NETWORKS YET. What does has to ask `GpuNetwork.saturation` first, every time the cloth's size changes.
// ====================================================================================================================

/** A GPU whose driver tells enough to calculate a [Saturation]. */
internal interface KnownCores {
    val cores: Cores

    /** What a workgroup of [program] takes up. */
    fun footprint(program: GpuProgram): Footprint
}

/**
 * What a GPU's driver tells of its cores, each of which works on several workgroups at once.
 *
 * @property count cores that are there on this card, without those its maker has turned off.
 * @property schedulers parts of a core that each have teams of their own to run. Each starts one instruction at a time.
 * @property registers 32-bit numbers that a core has room for, over all its invocations.
 * @property shared bytes that the workgroups on a core can share among themselves, all together.
 * @property teams subgroups a core keeps track of at most.
 * @property lanes invocations in a subgroup.
 * @property checked whether what is calculated for this family of GPUs was compared with timings on one of them.
 */
internal class Cores(
    val count: Int,
    val schedulers: Int,
    val registers: Int,
    val shared: Int,
    val teams: Int,
    val lanes: Int,
    val checked: Boolean,
) {
    /** How many workgroups of a program that takes up [footprint] fit on a core together. */
    fun holds(footprint: Footprint): Int {
        val each = (footprint.registers + GRAIN - 1) / GRAIN * GRAIN * lanes
        // A team's registers lie with its scheduler, so what two schedulers have left over does not make room for one more.
        val waiting = minOf(registers / schedulers / maxOf(each, 1), teams / schedulers)
        val inMemory = if (footprint.shared > 0) shared / footprint.shared else Int.MAX_VALUE
        return minOf(schedulers * waiting / footprint.teams(lanes), inMemory)
    }

    private companion object {
        /** Registers are given out in eights. */
        const val GRAIN = 8
    }
}

/**
 * What one workgroup of a program takes up on its core, as the driver made the program.
 *
 * @property registers 32-bit numbers each invocation keeps.
 * @property shared bytes the workgroup shares.
 * @property invocations how many there are in the workgroup.
 */
internal class Footprint(val registers: Int, val shared: Int, val invocations: Int) {
    fun teams(lanes: Int): Int = groups(invocations, lanes)
}

/**
 * How many vertices a program can work on before the GPU is full, calculated from the chip and the program once that is
 * made. Nothing is timed.
 *
 * Every further network on the same cloth costs little while all of their rows, one for each vertex, are on the cores together. One
 * row more, and some workgroups have to wait until others end. On an RTX 4080 76 cores hold 4 workgroups of 32 rows each,
 * 9,728 rows: a proposal took .063 ms for 256 to 4,864 rows, .071 for 9,728 and .104 for 9,984.
 *
 * There are smaller steps on the way, each time the cores have to take one workgroup more, which this does not tell: with 3
 * workgroups of 64 rows to a core, 14,592 rows in all, the same card took .046 ms for 9,604 rows, .056 for 9,801, .060 for 14,400
 * and .074 for 14,641.
 *
 * @param rows vertices to a workgroup.
 */
internal class Saturation(private val cores: Cores, footprint: Footprint, private val rows: Int) {
    /** Whether the calculation was compared with timings for this family of GPUs. */
    val checked: Boolean = cores.checked
    private val groupsAtOnce = cores.count * cores.holds(footprint)

    /** The most rows that are on the cores together. Workgroups that are not full count as if they were. */
    val full: Int = groupsAtOnce * rows

    /** How often the cores have to be filled to work on [vertices] vertices. */
    fun loads(vertices: Int): Int = groups(groups(vertices, rows), maxOf(groupsAtOnce, 1))

    /**
     * How many networks to work at once on [vertices] vertices without going past [full]: always one at least, and just one
     * on a GPU of a family that was never timed.
     */
    fun networks(vertices: Int): Int = if (checked) maxOf(groupsAtOnce / maxOf(groups(vertices, rows), 1), 1) else 1
}
