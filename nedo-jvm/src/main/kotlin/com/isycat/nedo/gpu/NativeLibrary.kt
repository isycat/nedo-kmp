package com.isycat.nedo.gpu

import java.io.InputStream
import java.lang.foreign.Arena
import java.lang.foreign.SymbolLookup
import java.nio.file.FileSystemException
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.HexFormat

/**
 * Finds nedo's native library: where the system property `nedo.library` says, or else inside this jar, which has one for
 * each platform. An operating system loads libraries from files only, so the one in the jar is copied out first.
 */
internal object NativeLibrary {
    private const val PROPERTY = "nedo.library"

    /** Loads the library, which then stays loaded for as long as the program runs. */
    fun open(): SymbolLookup {
        System.getProperty(PROPERTY)?.let { return load(Path.of(it)) }
        val resource = "/com/isycat/nedo/native/${platform()}"
        val library = NativeLibrary::class.java.getResourceAsStream(resource)?.use(InputStream::readAllBytes)
            ?: throw UnsatisfiedLinkError("this build of nedo-jvm has no native library for this platform ($resource)")
        return if (windows) load(kept(library)) else loadAndDelete(library)
    }

    private val windows = System.getProperty("os.name").startsWith("Windows")

    private fun platform(): String {
        val system = System.getProperty("os.name")
        val processor = when (val name = System.getProperty("os.arch")) {
            "amd64", "x86_64" -> "x64"
            "aarch64" -> "arm64"
            else -> name
        }
        return when {
            windows -> "windows-$processor/nedo.dll"
            system.startsWith("Mac") -> "macos-$processor/libnedo.dylib"
            else -> "${system.lowercase()}-$processor/libnedo.so"
        }
    }

    private fun load(file: Path): SymbolLookup = SymbolLookup.libraryLookup(file, Arena.global())

    /** Leaves nothing behind: a loaded file can be deleted, and lives on until the program ends. Nobody else can write to it. */
    private fun loadAndDelete(library: ByteArray): SymbolLookup {
        val folder = Files.createTempDirectory("nedo")
        val file = folder.resolve("nedo")
        try {
            return load(Files.write(file, library))
        } finally {
            Files.deleteIfExists(file)
            Files.delete(folder)
        }
    }

    /**
     * Windows does not delete a file that is loaded, so there the same one is kept from run to run, under a name that says
     * what is in it. A file that holds something else, such as half a library, is replaced.
     */
    private fun kept(library: ByteArray): Path {
        val hash = HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(library)).take(HASH)
        val file = Path.of(System.getProperty("java.io.tmpdir"), "nedo-$hash.dll")
        fun there() = Files.exists(file) && Files.readAllBytes(file).contentEquals(library)
        if (there()) return file
        val written = Files.createTempFile("nedo", ".dll")
        try {
            Files.write(written, library)
            try {
                Files.move(written, file, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
            } catch (refused: FileSystemException) {
                // Another program that started at the same moment may have put it there and loaded it.
                if (!there()) throw refused
            }
        } finally {
            Files.deleteIfExists(written)
        }
        return file
    }

    private const val HASH = 16
}
