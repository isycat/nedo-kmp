import org.jetbrains.kotlin.gradle.ExperimentalWasmDsl
import org.jetbrains.kotlin.gradle.plugin.mpp.KotlinNativeTarget
import org.jetbrains.kotlin.gradle.plugin.mpp.NativeBuildType
import org.jetbrains.kotlin.konan.target.KonanTarget

val wgpuDir = layout.buildDirectory.dir("wgpu-native")
val wgpuTools = layout.projectDirectory.dir("tools/wgpu-native")
val interop = layout.projectDirectory.dir("src/nativeInterop/cinterop")

interface Commands {
    @get:javax.inject.Inject
    val exec: ExecOperations
}

val wgpuSource by tasks.registering {
    description = "Fetches wgpu-native at the pinned release and applies tools/wgpu-native to it."
    val release = libs.versions.wgpu.native.get()
    val source = wgpuDir.map { it.dir("source") }
    val patches = listOf("bindings-made-ahead.patch", "additions.patch").map { wgpuTools.file(it).asFile }
    val bindings = wgpuTools.file("bindings.rs").asFile
    val commands = objects.newInstance<Commands>().exec
    inputs.property("release", release)
    inputs.files(patches, bindings)
    outputs.dir(source)
    doLast {
        val dir = source.get().asFile
        dir.deleteRecursively()
        commands.exec {
            commandLine(
                "git", "-c", "advice.detachedHead=false", "-c", "core.autocrlf=false", "clone", "--quiet", "--depth", "1", "--branch",
                release, "--recurse-submodules", "--shallow-submodules", "https://github.com/gfx-rs/wgpu-native", dir.path,
            )
        }
        commands.exec {
            workingDir(dir)
            commandLine(listOf("git", "apply", "--ignore-whitespace") + patches.map { it.path })
        }
        bindings.copyTo(dir.resolve("ffi/bindings.rs"), overwrite = true)
    }
}

val vulkanDir = layout.buildDirectory.dir("vulkan-headers/source")

val vulkanHeaders by tasks.registering {
    description = "Fetches Vulkan's C headers at the pinned release."
    val release = libs.versions.vulkan.headers.get()
    val source = vulkanDir
    val commands = objects.newInstance<Commands>().exec
    inputs.property("release", release)
    outputs.dir(source)
    doLast {
        val dir = source.get().asFile
        dir.deleteRecursively()
        commands.exec {
            commandLine(
                "git", "-c", "advice.detachedHead=false", "clone", "--quiet", "--depth", "1", "--branch", release,
                "https://github.com/KhronosGroup/Vulkan-Headers", dir.path,
            )
        }
    }
}

val shaderSources by tasks.registering {
    description = "Turns src/commonMain/wgsl into Kotlin constants, so that every platform computes with the same shaders."
    val shaders = layout.projectDirectory.dir("src/commonMain/wgsl")
    val output = layout.buildDirectory.dir("generated/shaders")
    inputs.dir(shaders)
    outputs.dir(output)
    doLast {
        val constants = shaders.asFile.listFiles().orEmpty().filter { it.extension == "wgsl" }.sorted().joinToString("\n") { file ->
            val code = file.readText().replace("\r\n", "\n")
            check("\"\"\"" !in code && '$' !in code) { "${file.name} holds characters a raw Kotlin string cannot" }
            "    const val ${file.nameWithoutExtension.uppercase()} = \"\"\"\n$code\"\"\"\n"
        }
        val file = output.get().file("com/isycat/nedo/gpu/Shaders.kt").asFile
        file.parentFile.mkdirs()
        file.writeText("package com.isycat.nedo.gpu\n\ninternal object Shaders {\n$constants}\n")
    }
}

/** The programs made ahead of time, which tools/spirv describes, as Kotlin objects: EncodeSpirv, UpdatePlain16Spirv and so on. */
fun spirvSources(folder: String, vararg ways: String) = ways.flatMap { way -> listOf("encode$way", "update$way") }.map { program ->
    val name = program.split('_').joinToString("") { it.replaceFirstChar(Char::uppercase) } + "Spirv"
    tasks.register<EmbedFile>("embed$name") {
        file = layout.projectDirectory.file("$folder/$program.spv")
        packageName = "com.isycat.nedo.gpu"
        objectName = name
        origin = "$folder/$program.spv"
        output = layout.buildDirectory.dir("generated/spirv/$program")
    }
}

val cudaPrograms by tasks.registering(PackCudaPrograms::class) {
    description = "Packs the programs made ahead of time for CUDA, which tools/cuda describes, into a Kotlin object."
    programs = layout.projectDirectory.dir("src/vulkanMain/cuda")
    output = layout.buildDirectory.dir("generated/cuda")
}

/** The graphics API each native target computes with, and the Rust target its library is built for. */
class NativeGpu(val rustTarget: String, val features: String)

fun nativeGpu(target: KonanTarget): NativeGpu = when (target) {
    KonanTarget.MINGW_X64 -> NativeGpu("x86_64-pc-windows-gnu", "wgsl,vulkan")
    KonanTarget.LINUX_X64 -> NativeGpu("x86_64-unknown-linux-gnu", "wgsl,vulkan")
    KonanTarget.MACOS_ARM64 -> NativeGpu("aarch64-apple-darwin", "wgsl,metal")
    else -> error("No WebGPU library for $target")
}

kotlin {
    @OptIn(ExperimentalWasmDsl::class)
    wasmJs {
        // The GPU tests run in a browser, which has WebGPU. Node has none. Chrome is found through CHROME_BIN.
        browser { testTask { useKarma { useChromeHeadless() } } }
    }

    // Linux and Windows compute with Vulkan directly.
    applyDefaultHierarchyTemplate {
        common {
            group("native") {
                group("vulkan") {
                    group("linux") { withLinuxX64() }
                    group("mingw") { withMingwX64() }
                }
            }
        }
    }

    targets.withType<KotlinNativeTarget>().configureEach {
        if (konanTarget != KonanTarget.MACOS_ARM64) {
            compilations.getByName("main").cinterops.create("vulkan") {
                definitionFile.set(interop.file("vulkan.def"))
                includeDirs(vulkanDir.map { it.dir("include") })
                tasks.named(interopProcessingTaskName) { dependsOn(vulkanHeaders) }
            }
            compilations.getByName("main").cinterops.create("cuda") { definitionFile.set(interop.file("cuda.def")) }
        }
        val gpu = nativeGpu(konanTarget)
        val name = name.replaceFirstChar(Char::uppercase)
        val library = wgpuDir.map { it.file("lib/${gpu.rustTarget}/libwgpu_native.a") }
        val names = wgpuDir.map { it.file("lib/${gpu.rustTarget}/include/nedo_wgpu_names.h") }
        // Timings on a real card are taken with an optimised program: linkReleaseTestLinuxX64 and the like.
        binaries.test(listOf(NativeBuildType.RELEASE))
        val build = tasks.register<BuildWgpu>("buildWgpu$name") {
            group = "build"
            description = "Builds wgpu-native as a static library for ${gpu.rustTarget} with cargo."
            dependsOn(wgpuSource)
            release = libs.versions.wgpu.native
            toolchain = libs.versions.rust
            rustTarget = gpu.rustTarget
            features = gpu.features
            prefix = "nedo_"
            changes.from(wgpuTools.file("bindings-made-ahead.patch"), wgpuTools.file("additions.patch"), wgpuTools.file("bindings.rs"))
            source = wgpuDir.map { it.dir("source") }
            cargoTarget = wgpuDir.map { it.dir("target") }
            this.library = library
            this.names = names
            // CI puts libraries it has already built in place.
            val prebuilt = providers.gradleProperty("wgpuPrebuilt").isPresent
            onlyIf("wgpuPrebuilt is not set") { !prebuilt }
        }
        compilations.getByName("main").cinterops.create("wgpu") {
            definitionFile.set(interop.file("wgpu.def"))
            includeDirs(
                interop,
                names.map { it.asFile.parentFile },
                wgpuDir.map { it.dir("source/ffi") },
                wgpuDir.map { it.dir("source/ffi/webgpu-headers") },
            )
            extraOpts("-libraryPath", library.get().asFile.parentFile.path, "-staticLibrary", library.get().asFile.name)
            tasks.named(interopProcessingTaskName) {
                dependsOn(build)
                inputs.file(library)
                inputs.file(names)
            }
        }
    }

    sourceSets {
        commonMain {
            kotlin.srcDir(shaderSources)
            dependencies { api(project(":nedo-sim")) }
        }
        nativeMain { spirvSources("src/nativeMain/spirv", "_any_maker", "_plain_16", "_plain_8").forEach { kotlin.srcDir(it) } }
        named { it == "vulkanMain" }.configureEach { kotlin.srcDir(cudaPrograms) }
        // The library has no use for what only NVIDIA's cards can do through Vulkan, since it uses them through CUDA.
        val proof = spirvSources("src/vulkanTest/spirv", "")
        named { it == "vulkanTest" }.configureEach { proof.forEach { kotlin.srcDir(it) } }
        commonTest { dependencies { implementation(project(":nedo-weights")) } }
        named { !it.startsWith("common") && !it.startsWith("wasm") }.configureEach {
            languageSettings.optIn("kotlinx.cinterop.ExperimentalForeignApi")
        }
        named { it.startsWith("wasmJs") }.configureEach { languageSettings.optIn("kotlin.js.ExperimentalWasmJsInterop") }
    }
}

// Node has no WebGPU, so the tests of this module run in the browser only (wasmJsBrowserTest).
tasks.matching { it.name == "wasmJsNodeTest" }.configureEach { enabled = false }
