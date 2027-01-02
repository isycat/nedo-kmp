package com.isycat.nedo.gpu

import kotlin.io.encoding.Base64

/**
 * A program in NVIDIA's assembly, PTX, which the driver makes into what its card runs.
 *
 * @property text a C string.
 * @property workgroup how many invocations a workgroup has along x, y and z.
 * @property counted whether it has a second way in, for work whose workgroups the card counts.
 */
internal class CudaAssembly(val text: ByteArray, val workgroup: List<Int>, val counted: Boolean)

/** What makes the code of a program into the program for a card, or has it ready. Null where it can not. */
internal fun interface CudaMaker {
    fun assembly(code: String, entry: String): CudaAssembly?
}

/** The numbers [given] to a program, which are set once it is loaded, so that one made ahead of time serves every scene. */
internal class CudaCode(code: String) {
    val numbers: Map<String, Int> = NUMBER.findAll(code).associate { it.groupValues[1] to it.groupValues[2].toUInt().toInt() }

    /** The code as it is made into a program, which says only the names of those numbers. */
    val text: String = if (numbers.isEmpty()) code else NUMBER.replace(code) { "override ${it.groupValues[1]}: u32;" }

    private companion object {
        val NUMBER = Regex("""const (\w+): u32 = (\d+)u;$GIVEN""")
    }
}

/**
 * The library's programs made ahead of time by tools/cuda, so that NVIDIA's compiler does not have to be there. They lie
 * in src/vulkanMain/cuda, and the build packs them together, all compressed as one: for each a line with its name, its
 * workgroup, whether it has the way in for counted work and how many bytes follow, which are the program.
 */
internal object CudaAhead : CudaMaker {
    private val programs: Map<String, CudaAssembly> by lazy {
        val packed = CudaProgramsPacked.base64.map { Base64.decode(it) }.let { parts ->
            val all = ByteArray(parts.sumOf { it.size })
            parts.fold(0) { at, part -> part.copyInto(all, at).let { at + part.size } }
            all
        }
        val bytes = Inflate(packed, 0, CudaProgramsPacked.SIZE).unpack()
        buildMap {
            var at = 0
            while (at < bytes.size) {
                val end = (at until bytes.size).first { bytes[it] == '\n'.code.toByte() }
                val words = bytes.decodeToString(at, end).split(' ')
                val numbers = words.drop(1).map { it.toInt() }
                at = end + 1 + numbers.last()
                put(words[0], CudaAssembly(bytes.copyOfRange(end + 1, at) + 0, numbers.take(AXES), numbers[AXES] == 1))
            }
        }
    }

    /** The names of all there are. */
    val names: Set<String> get() = programs.keys

    override fun assembly(code: String, entry: String): CudaAssembly? = programs[name(code, entry)]

    /** What the program at [entry] of [code] is called, which changes with the code: FNV-1a over its characters. */
    fun name(code: String, entry: String): String {
        val hash = code.fold(OFFSET) { hash, letter -> (hash xor letter.code.toULong()) * PRIME }
        return "$entry-${hash.toString(HEX).padStart(DIGITS, '0')}"
    }

    private const val AXES = 3
    private const val OFFSET = 0xcbf29ce484222325uL
    private const val PRIME = 0x100000001b3uL
    private const val HEX = 16
    private const val DIGITS = 16
}
