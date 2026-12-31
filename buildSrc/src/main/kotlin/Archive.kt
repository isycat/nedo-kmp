import java.io.ByteArrayOutputStream
import java.io.File

/**
 * Static libraries, as far as renaming the symbols in them needs. What LLVM writes for a function of a Windows DLL
 * is no object file but a short record of the two names, which llvm-objcopy refuses. The names are Windows's own and
 * must stay as they are, so those records are taken out while the rest is renamed.
 */
internal object Archive {
    private const val MAGIC = "!<arch>\n"
    private const val HEADER = 60
    private const val NAME = 16
    private const val SIZE_AT = 48
    private const val SIZE_END = 58

    /** Takes the import records out of [file] and returns them. */
    fun takeImports(file: File): List<ByteArray> {
        val bytes = file.readBytes()
        check(String(bytes, 0, MAGIC.length, Charsets.ISO_8859_1) == MAGIC) { "$file is not a static library" }
        val imports = ArrayList<ByteArray>()
        val rest = ByteArrayOutputStream(bytes.size)
        rest.write(bytes, 0, MAGIC.length)
        var at = MAGIC.length
        while (at + HEADER <= bytes.size) {
            val size = String(bytes, at + SIZE_AT, SIZE_END - SIZE_AT, Charsets.ISO_8859_1).trim().toInt()
            val start = at + HEADER
            val next = minOf(start + size + size % 2, bytes.size)
            if (isImport(bytes, start, size)) imports.add(bytes.copyOfRange(start, start + size)) else rest.write(bytes, at, next - at)
            at = next
        }
        if (imports.isNotEmpty()) file.writeBytes(rest.toByteArray())
        return imports
    }

    /**
     * Puts [imports] at the end of [file] and takes out its index of symbols, which does not know them. It must be
     * made again after this: llvm-ar makes one only where there is none.
     */
    fun add(file: File, imports: List<ByteArray>) {
        val bytes = file.readBytes()
        val out = ByteArrayOutputStream(bytes.size)
        out.write(bytes, 0, MAGIC.length)
        var rest = MAGIC.length
        while (String(bytes, rest, NAME, Charsets.ISO_8859_1).trim() == "/") {
            val size = String(bytes, rest + SIZE_AT, SIZE_END - SIZE_AT, Charsets.ISO_8859_1).trim().toInt()
            rest += HEADER + size + size % 2
        }
        out.write(bytes, rest, bytes.size - rest)
        for (record in imports) {
            val header = "import/".padEnd(NAME) + "0".padEnd(12) + "0".padEnd(6) + "0".padEnd(6) + "644".padEnd(8) +
                record.size.toString().padEnd(SIZE_END - SIZE_AT) + "`\n"
            out.write(header.toByteArray(Charsets.ISO_8859_1))
            out.write(record)
            if (record.size % 2 == 1) out.write('\n'.code)
        }
        file.writeBytes(out.toByteArray())
    }

    /** A record begins with a machine of 0 and 0xFFFF where an object file has its machine and count of sections. */
    private fun isImport(bytes: ByteArray, start: Int, size: Int): Boolean =
        size >= 6 && bytes[start].toInt() == 0 && bytes[start + 1].toInt() == 0 &&
            bytes[start + 2].toInt() == -1 && bytes[start + 3].toInt() == -1 &&
            // The same start with a version of 1 or more is an object file with many sections.
            bytes[start + 4].toInt() == 0 && bytes[start + 5].toInt() == 0
}
