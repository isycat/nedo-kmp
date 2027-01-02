# nedo-kmp

Cloth simulation in Kotlin Multiplatform: a port of the
[Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo) by Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles
Macklin and Anka He Chen that runs on any maker's GPU. It computes with Vulkan, Metal or WebGPU, and on NVIDIA cards with CUDA, on Linux,
Windows, macOS, on the JVM and in the browser, with the weights the authors published. Nothing but the GPU's driver has to be installed.

This is an independent port. The NeDO authors have no part in it. Their paper is <https://arxiv.org/abs/2612.31513>.

## Use

The modules are published to <https://repo.isycat.com> for `linuxX64`, `mingwX64`, `macosArm64` and `wasmJs`:

```kotlin
// settings.gradle.kts
dependencyResolutionManagement {
    repositories {
        mavenCentral()
        maven("https://repo.isycat.com") { content { includeGroup("com.isycat") } }
    }
}

// build.gradle.kts
kotlin {
    sourceSets.commonMain.dependencies {
        implementation("com.isycat:nedo-gpu:0.1.1")
        implementation("com.isycat:nedo-weights:0.1.1")
    }
}
```

| Module | What it is |
| --- | --- |
| `nedo-gpu` | The solver on the GPU, in WGSL: WebGPU in the browser, Vulkan and Metal through its own copy of wgpu-native, whose symbols are renamed so that it links beside another |
| `nedo-jvm` | The solver on the GPU for programs on the JVM: see [On the JVM](#on-the-jvm) |
| `nedo-weights` | The weights the NeDO authors published, for cloth of 5 to 25 N/m at a 1/300 s step |
| `nedo-sim` | What both build on: the cloth model, step energy, the network, contact, and the solver on the processor in 64-bit floats |
| `nedo-exact` | Exact arithmetic, used to test that nothing passes through anything |

Units are metres, kilograms, seconds and newtons. Positions are three numbers a vertex, and gravity pulls along -y.

```kotlin
val model = ClothModel.ofRestMesh(rest, faces, ClothMaterial(density = 0.2, shear = 10.0, area = 20.0, bend = 1e-3), pinned)
val simulator = GpuSimulator(gpu, PublishedWeights.load())
simulator.start(Stage(model, Physics(), SolverSettings(iterations = 5), positions = rest)).use { simulation ->
    var cloth = simulation.advance()
    while (cloth.steps < 30) cloth = simulation.advance()
    println("after ${cloth.steps} steps the far corner is at y = ${cloth.positions[cloth.positions.size - 2]}")
}
```

- **The GPU** comes from `openGpu(onError = { ... }) { gpu -> ... }`, which gives null where there is none.
- **`advance` suspends** until the GPU answers, and takes several steps at a time. In a browser the answer arrives by
  itself. A native program calls `gpu.poll()` once a frame, or runs everything in `gpu.waitFor { ... }`.
- **A body** is a `Collider`: a closed triangle mesh whose triangles face outward, given to `Stage`. Under `GpuSimulator` it
  stands still. To move it, drive a `GpuSolver` yourself, with `Collider.moveTo` and `moveCollider` before each step.
- **Without a GPU**, `ProcessorSimulator` takes the place of `GpuSimulator`, with `NeuralOptimizer` or `NewtonOptimizer`.
- **At rest or not** is told by `RestRule`, from the forces and speeds `advance` returns.

`ReadmeTest` in `nedo-gpu` is this example in full.

### On the JVM

`nedo-jvm` has the same classes as `nedo-gpu`, in the same package, so the example above runs there as it stands. It comes
with the first release after 0.1.1.

```kotlin
dependencies {
    implementation("com.isycat:nedo-jvm:<version>")
    implementation("com.isycat:nedo-weights:<version>")
}
```

It needs Java 22 or later, on Linux (x64), Windows (x64) or macOS (arm64). The solver is the same native build as on those
platforms, called through Java's foreign function interface. The jar carries it, so nothing has to be installed. Start
the program with `--enable-native-access=ALL-UNNAMED`, or Java warns that native code is used.

- **To draw the cloth**, show a `GpuSolver` with a `GpuView`. Its `vertices.segment` is a `MemorySegment` on the very memory the
  native library writes, and `vertices.address` is where that starts, for a graphics API. Nothing is copied onto the Java heap.
- **`advance` and `read`** give arrays, as everywhere, which are copies.
- **What was made on a GPU** is closed with it at the latest. Memory that is gone throws when it is read.
- **Not there**: programs and buffers of your own on the library's GPU. `Gpu` has only what a simulation needs.

`nedo-native` is the C interface between the two. It is not published, and changes as `nedo-jvm` does.

## How it works

A time step is an energy to be made small. Each proposal takes the energy's gradient, and a small graph network turns it
into a move for every vertex. Planar Divide and Truncate then cuts each move short of the plane between a vertex or edge
and its near neighbours, so that they cannot cross. The search for neighbours runs again only once a vertex has gone as far
as the last one allowed for.

Everything runs on the GPU, in the WGSL programs of `nedo-gpu/src/commonMain/wgsl`, and nothing is read back within a step.
The network is worked in the way that suits the card, and `GpuSimulator` times the candidates on the first cloth it is given:
with cooperative matrices where Vulkan has them, in 16-bit floats or in 8-bit numbers.

## Cloth against a body

`SolverSettings.bodyAsPlanes` chooses between two ways, and is off by default.

| | off, the default | on |
| --- | --- | --- |
| What the cloth meets | the nearest plane of the body at each vertex, found for every proposal, and the body's triangles | the nearest plane at each vertex, found once a step |
| Cloth and body pass through each other | no, not even a triangle's middle | vertices are pushed out, but a triangle between them may be poked through |
| A moving body | goes as far as the cloth in its way makes room, and catches up | is where it is told to be from the start of the step |
| Proposals after a hard hit | 60 (`hitIterations`), where the body falls over 8 mm behind, 4 of them in one step | 15, where cloth is first guessed over 8 mm deep |
| In the NeDO reference | `JointBody` | `Solver`, which its `two-layers` scene uses |
| Use it for | putting a garment on, anything tight, a body with large triangles | fine cloth on a fast body, such as a dance, and comparisons with NeDO |

**Draw the body where the solver has it**, not where you told it to go, when it moves and this is off: `GpuSolver.read` gives the
body's vertices after the cloth's. No triangle of the cloth passes through that body, while cloth in its way may keep it up to a few
centimetres behind its pose for some steps, as where the pose has an arm go into the chest and cloth lies between. A vertex that is
over 4 cm behind goes through the cloth.

**Do not turn it on for tight garments.** Three garments that close around a body or a limb were tried with it: a snug band, a
glove's arm that grips, and leggings of knitted cloth. All three close and stay outside with it off. With it on the cloth
passed through itself or the body in 690, 1,268 and 5,049 places once the seams were closed. The likely cause is that only vertices are pushed
out: cloth drawn tight over a bulge, or over an edge between two large triangles, lies on its vertices, and the body comes through between
them. Nothing notices, because the body's triangles are not in the lists of what may touch. More proposals were not tried as a cure.

How deep cloth went when it was hit fast, at most, with 5 proposals a step and the extra ones after a hit. These are the small scenes
of `GpuFastClothTest`, on Vulkan emulated on a processor, one start each:

| Scene | off, mm | on, mm |
| --- | --- | --- |
| Three sheets thrown at a ball at 3 m/s | 0.0 | 0.0 |
| The same, with a mesh of 8 mm | 0.0 | 0.0 |
| A stretched tube let go around a ball | 0.0 | 0.0 |
| A ball that darts through sheets at 3 m/s | 0.9 | 0.5 |
| The same at 8 m/s | 2.1 | 3.8 |

The off column has the default settings, the on column the search distance of 8 mm of NeDO's scenes. Without extra proposals after a hit
(`hitIterations = 0`) the ball at 8 m/s goes 35 mm in with it off.

## Speed

Milliseconds a time step, lower is better. NeDO's own CUDA code and this port ran by turns on the same NVIDIA L4, on NeDO's own
`two-layers` scene, with 5 proposals a step, 1,000 steps after 100 to warm up. Each number is the middle of the turns, with the
lowest and highest behind it. The two sessions were on two machines, so compare only within a table.

| 31 December 2026, NVIDIA L4 | ms a step | against NeDO's CUDA |
| --- | --- | --- |
| **NeDO's own code**, CUDA | 3.49 (3.34 to 3.58) | |
| This port, CUDA | **2.45** (2.44 to 2.46) | 30% less time |
| This port in Chrome, network in 8-bit numbers | 4.69 (4.69 to 4.69) | 34% more time |

| 2 January 2027, NVIDIA L4 | ms a step | against NeDO's CUDA |
| --- | --- | --- |
| **NeDO's own code**, CUDA | 3.39 (3.35 to 3.39) | |
| This port, Vulkan with `VK_KHR_cooperative_matrix` | **2.92** (2.89 to 2.97) | 14% less time |
| This port, WebGPU outside a browser (wgpu on Vulkan), the same extension | **2.96** (2.90 to 2.99) | 13% less time |
| This port, Vulkan, matrix cores switched off | 4.07 (4.01 to 4.11) | 20% more time |
| This port, WebGPU outside a browser, matrix cores switched off | 4.08 (4.04 to 4.13) | 20% more time |

What to know before quoting these:

- One card and one scene. On an RTX 4080 the gap was smaller: an earlier version through CUDA took 1.52 ms where NeDO's took 1.81, 16%
  less, in the same container on `two-layers`. Other scenes have not been timed beside NeDO's code.
- Nothing has been timed on AMD, Intel or Apple GPUs. The rows with matrix cores switched off ran on the L4 too: they say what the cores
  are worth there, not how fast a card of another maker is.
- All rows are of one version of the solver. What came after it has not been timed on an L4, among it the programs for CUDA that are made
  ahead of time and a faster network for Vulkan's matrix cores.
- They are with `bodyAsPlanes` on, NeDO's own way for that scene. The default way does more and takes longer, and is not in the tables.
- Extra proposals after a hard hit (`hitIterations`) were off.
- This port does less work in places. It looks for neighbours within 6 mm where NeDO's scene says 8, ahead along the way of each vertex, and
  lists under a third of the pairs. It first moves the whole cloth by its mean way. NeDO's casts a ray to tell whether cloth is inside
  a body, where this port goes by the nearest surface.
- The cloth is not the same to the last digit. After 20 steps this port's lies about 1.3 mm from NeDO's, where two runs of NeDO's own code
  lie 0.4 mm apart. After 300 steps the middle of the cloth was 5 to 7 mm lower than NeDO's in the first session
  and 4 to 6 mm higher in the second.
- Chrome was headless, on Linux, with 16-bit floats switched on by a flag that it leaves off on NVIDIA cards there.
- The comparison is with NeDO's CUDA code only. Its authors also show WebGPU demos in the browser, which are not compared here.

`ExampleScene` in the tests of `nedo-gpu` is the program that was timed. It runs NeDO's own scenes, which their README
says where to get: see [Timing](#timing).

## Build

You need git, JDK 21, for `nedo-jvm` also JDK 25, and [Rust](https://rustup.rs) with the toolchain named in `gradle/libs.versions.toml`. The first build
fetches wgpu-native's source and compiles it once per target.

```
rustup toolchain install 1.99.1 --profile minimal --component llvm-tools
rustup target add --toolchain 1.99.1 x86_64-unknown-linux-gnu    # and x86_64-pc-windows-gnu, aarch64-apple-darwin

./gradlew :nedo-gpu:compileKotlinLinuxX64     # or MingwX64, MacosArm64, WasmJs
./gradlew publishToMavenLocal                 # every target this machine can build
```

| Task | What it does |
| --- | --- |
| `./gradlew lint` | ktlint and detekt on every module |
| `./gradlew ktlintFormat` | Puts the code in the style `lint` asks for |
| `./gradlew :nedo-sim:linuxX64Test` | The solver on the processor. Also `mingwX64Test`, `macosArm64Test`, `wasmJsNodeTest`, `jvmTest` |
| `./gradlew :nedo-gpu:linuxX64Test` | The solver on the GPU, or on Mesa's lavapipe where there is none |
| `./gradlew :nedo-jvm:test` | The solver on the GPU, called from the JVM. With `NEDO_TIMINGS=1` it also says what the calls cost |
| `CHROME_BIN=/path/to/chrome ./gradlew :nedo-gpu:wasmJsBrowserTest` | The same in headless Chrome. Without a GPU it takes over half an hour |

To work on the library together with a program that uses it, add `includeBuild("../nedo-kmp")` to that program's
`settings.gradle.kts`.

### Timing

```
./gradlew :nedo-gpu:linkReleaseTestLinuxX64
NEDO_EXAMPLE=/path/to/nedo/examples/configs/two-layers.yaml NEDO_ITERATIONS=5 NEDO_STEPS=1100 NEDO_WARM=100 \
    nedo-gpu/build/bin/linuxX64/releaseTest/test.kexe --ktest_filter='*ExampleScene*'
```

An NVIDIA card from the RTX 30 series on, with a driver from version 550 on, is used through CUDA, any other through Vulkan. `NEDO_GPU=direct` uses Vulkan instead, and `NEDO_GPU=wgpu` Vulkan through wgpu. The comment on
`ExampleScene` lists the other settings.

The programs for CUDA are made ahead of time. After a change to a program `nedo-gpu/tools/cuda/ahead.sh` makes them again, and a test
fails until it has: see `nedo-gpu/tools/cuda/README.md`.

### Releases

Every push to `main` is built and tested on Linux, Windows and macOS and for the web. A tag `release-<version>` on `main` is
also published.

## Licence

AGPL 3.0, see `LICENSE`. The weights the NeDO authors published stay under their Apache 2.0 licence, and so does what
this port takes from NeDO, Newton and Warp: `NOTICE` and `third-party/README.md` name it all.
