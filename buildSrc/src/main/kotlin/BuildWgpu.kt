import org.gradle.api.DefaultTask
import org.gradle.api.file.ConfigurableFileCollection
import org.gradle.api.file.DirectoryProperty
import org.gradle.api.file.RegularFileProperty
import org.gradle.api.provider.Property
import org.gradle.api.tasks.Input
import org.gradle.api.tasks.InputFiles
import org.gradle.api.tasks.Internal
import org.gradle.api.tasks.OutputFile
import org.gradle.api.tasks.PathSensitive
import org.gradle.api.tasks.PathSensitivity
import org.gradle.api.tasks.TaskAction
import org.gradle.process.ExecOperations
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.OutputStream
import javax.inject.Inject

/**
 * Builds wgpu-native as a static library for one Rust target with cargo, and gives every symbol in it a name of the
 * library's own.
 *
 * A static Rust library brings Rust's standard library along, and an app may link another copy of wgpu-native, as one
 * that draws with ditto3D-renderer does. Two copies under the same names cannot be linked into one program. So every
 * symbol here gets [prefix] in front, WebGPU's own functions included, and [names] is a C header that gives those
 * functions the same new names wherever `webgpu.h` is read after it.
 */
abstract class BuildWgpu : DefaultTask() {
    @get:Input
    abstract val release: Property<String>

    @get:Input
    abstract val toolchain: Property<String>

    @get:Input
    abstract val rustTarget: Property<String>

    @get:Input
    abstract val features: Property<String>

    @get:Input
    abstract val prefix: Property<String>

    @get:InputFiles
    @get:PathSensitive(PathSensitivity.NAME_ONLY)
    abstract val changes: ConfigurableFileCollection

    @get:Internal
    abstract val source: DirectoryProperty

    @get:Internal
    abstract val cargoTarget: DirectoryProperty

    @get:OutputFile
    abstract val library: RegularFileProperty

    @get:OutputFile
    abstract val names: RegularFileProperty

    @get:Inject
    abstract val exec: ExecOperations

    @TaskAction
    fun build() {
        run(
            "cargo", "build", "--release", "--quiet", "--lib", "--no-default-features",
            "--features", features.get(), "--target", rustTarget.get(),
            extra = if (rustTarget.get() == WINDOWS && File.separatorChar == '\\') windowsImports() else emptyMap(),
        )
        val built = cargoTarget.get().file("${rustTarget.get()}/release/libwgpu_native.a").asFile
        built.copyTo(library.get().asFile, overwrite = true)
        rename()
    }

    /**
     * Rust makes the import libraries of Windows's own DLLs with MinGW's dlltool, which a Windows machine without
     * MinGW does not have. LLVM's archiver, one of Rust's own tools, is dlltool too when it is called by that name.
     */
    private fun windowsImports(): Map<String, String> {
        val dlltool = temporaryDir.resolve("llvm-dlltool.exe")
        tools().resolve("llvm-ar.exe").copyTo(dlltool, overwrite = true)
        return mapOf("CARGO_TARGET_X86_64_PC_WINDOWS_GNU_RUSTFLAGS" to "-Cdlltool=${dlltool.path}")
    }

    /** Where the toolchain keeps LLVM's tools. */
    private fun tools(): File {
        val rust = File(output("rustc", "--print", "sysroot").trim())
        return rust.resolve("lib/rustlib/${output("rustc", "--print", "host-tuple").trim()}/bin")
    }

    private fun rename() {
        val file = library.get().asFile
        val tools = tools()
        val imports = Archive.takeImports(file)
        val symbols = output(
            tools.resolve("llvm-nm").path, "--defined-only", "--extern-only", "--format=just-symbols", "--quiet", file.path,
        ).lineSequence().filterNot { it.isBlank() || it.endsWith(":") }.toSortedSet()
        // Apple's linker names every C symbol with an underscore in front, which stays in front.
        val underscore = if ("apple" in rustTarget.get()) "_" else ""
        val renames = temporaryDir.resolve("names")
        renames.writeText(
            symbols.joinToString("\n", postfix = "\n") { "$it $underscore${prefix.get()}${it.removePrefix(underscore)}" },
        )
        run(tools.resolve("llvm-objcopy").path, "--redefine-syms=${renames.path}", file.path)
        if (imports.isNotEmpty()) {
            Archive.add(file, imports)
            run(tools.resolve("llvm-ar").path, "s", file.path)
        }
        val functions = symbols.map { it.removePrefix(underscore) }.filter { it.startsWith("wgpu") }
        names.get().asFile.writeText(
            "// Made by the build: the names WebGPU's functions have in the library's copy of wgpu-native.\n" +
                functions.joinToString("\n", postfix = "\n") { "#define $it ${prefix.get()}$it" },
        )
    }

    private fun output(vararg command: String): String = ByteArrayOutputStream().also { run(*command, output = it) }.toString()

    private fun run(vararg command: String, output: OutputStream = System.out, extra: Map<String, String> = emptyMap()) {
        exec.exec {
            workingDir(source)
            environment("CARGO_TARGET_DIR", cargoTarget.get().asFile.path)
            environment("RUSTUP_TOOLCHAIN", toolchain.get())
            environment(extra)
            commandLine(*command)
            standardOutput = output
        }
    }

    private companion object {
        const val WINDOWS = "x86_64-pc-windows-gnu"
    }
}
