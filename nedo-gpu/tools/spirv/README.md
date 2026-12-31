# Programs made into SPIR-V ahead of time

The two programs in `src/commonMain/glsl` keep what matrix cores make in registers from one layer of the network to the
next, as VK_NV_cooperative_matrix2 lets them. WGSL has no words for that and naga can not write it, so they are GLSL.
`make.sh` turns them into the SPIR-V in `src/nativeMain/spirv`, which the build puts into the library. Run it after every
change to the GLSL and commit both. No building machine needs a GLSL compiler that way.

They can be checked without a card. Mesa's driver for the processor has the extension from 26.3 on, as in Debian's
unstable release. It wants smaller matrices, so make them for it, build the tests, and make the real ones again:

    tools/spirv/make.sh processor && ../gradlew -p .. :nedo-gpu:linkReleaseTestLinuxX64 && tools/spirv/make.sh
    debootstrap --variant=minbase --include=mesa-vulkan-drivers,libvulkan1 sid /tmp/sid https://deb.debian.org/debian
    cp build/bin/linuxX64/releaseTest/test.kexe /tmp/sid/tmp/
    NEDO_GPU=direct chroot /tmp/sid /tmp/test.kexe --ktest_filter='*GpuOptimizerTest*'

Mesa 26.3 gets reductions of matrices it has to cut up wrong (`split_cmat_reduce_row_col` leaves out all rows of blocks but
the first), so the ones of 16 by 16 fail there.
