# nedo-kmp

Cloth simulation in Kotlin Multiplatform: a port of the
[Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo) by Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles
Macklin and Anka He Chen that needs no CUDA. It computes on the GPU with Vulkan, Metal or WebGPU, on Linux,
Windows, macOS, on the JVM and in the browser, with the weights the authors published.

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

## Speed

Milliseconds a time step, lower is better. On 30 December 2026 NeDO's own CUDA code and this port ran by turns on the same NVIDIA L4, on
NeDO's own `two-layers` scene, with 5 proposals a step, 1,000 steps after 100 to warm up. Each number is the middle of
the turns, with the lowest and highest behind it.

| First session | ms a step | against NeDO's CUDA |
| --- | --- | --- |
| **NeDO's own code**, CUDA | 3.40 (3.35 to 3.46) | |
| This port, Vulkan | **2.75** (2.72 to 2.77) | 19% less time |
| This port, WebGPU outside a browser (wgpu on Vulkan) | **2.76** (2.72 to 2.79) | 19% less time |
| This port through CUDA, for comparison only | 2.57 (2.56 to 2.57) | 24% less time |

| Second session | ms a step | against NeDO's CUDA |
| --- | --- | --- |
| **NeDO's own code**, CUDA | 3.30 (3.28 to 3.30) | |
| This port in Chrome 159, network in 8-bit numbers | 4.43 (4.39 to 4.43) | 34% more time |
| This port in Chrome 159, network in 16-bit floats | 4.76 (4.72 to 4.76) | 44% more time |

What to know before quoting these:

- One card and one scene, `two-layers`. They say nothing about other scenes, which have not been timed beside NeDO's code.
- Vulkan and WebGPU outside a browser use the card's matrix cores, which Chrome does not offer to a page. A card without
  them will be slower than the first table says.
- The comparison is with NeDO's CUDA code only. Its authors also show WebGPU demos in the browser, which are not compared here.
- Chrome was headless, on Linux. Chrome on Windows and every Mac are not timed yet.
- The cloth is not the same to the last digit. After 20 steps this port's lies 1.2 to 1.6 mm from NeDO's, where two runs
  of NeDO's own code lie 0.4 mm apart. The port keeps lists of near neighbours for longer and tells by the nearest surface
  whether cloth is inside a body, where NeDO counts the surfaces a ray crosses.
- After the first session a correction for rounding in the 16-bit network was added. It gives the GPU no more to do, and
  the Vulkan and WebGPU rows were not timed again.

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

`NEDO_GPU=direct` uses Vulkan without wgpu in between. The comment on `ExampleScene` lists the other settings, and
`nedo-gpu/tools/cuda` runs the same programs through CUDA.

### Releases

Every push to `main` is built and tested on Linux, Windows and macOS and for the web. A tag `release-<version>` on `main` is
also published.

## Licence

AGPL 3.0, see `LICENSE`. The weights the NeDO authors published stay under their Apache 2.0 licence, and so does what
this port takes from NeDO, Newton and Warp: `NOTICE` and `third-party/README.md` name it all.
