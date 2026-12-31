package com.isycat.nedo.sim

/**
 * The trained numbers of a [LearnedOptimizer], by the names the NeDO reference gives them.
 *
 * @property width the size of a vertex's hidden state.
 * @property depth how many message-passing blocks the network has.
 * @property initialScale the step scale a fresh solve starts from, m.
 * @property tensors the numbers of each tensor, by its name.
 */
public class OptimizerWeights(
    public val width: Int,
    public val depth: Int,
    public val initialScale: Double,
    public val tensors: Map<String, FloatArray>,
) {
    /** The tensor called [name], which must hold [size] numbers. */
    public fun tensor(name: String, size: Int): FloatArray {
        val values = tensors[name] ?: throw IllegalArgumentException("The weights hold no tensor called $name")
        require(values.size == size) { "The tensor $name holds ${values.size} numbers, not $size" }
        return values
    }

    /** How many trained numbers there are in all. */
    public val parameterCount: Int get() = tensors.values.sumOf { it.size }

    public companion object {
        /**
         * Reads a checkpoint as the NeDO authors publish it: a PyTorch `.pt` file, which is a zip archive of raw 32-bit
         * float arrays and a pickled table that names them. No Python is involved.
         *
         * @throws IllegalArgumentException when [file] is not such a checkpoint.
         */
        public fun parse(file: ByteArray): OptimizerWeights {
            val entries = StoredZip(file).entries
            val table = requireNotNull(entries.keys.firstOrNull { it.endsWith("/data.pkl") }) {
                "Not a PyTorch checkpoint: it has no data.pkl"
            }
            val folder = table.removeSuffix("data.pkl")
            val root = Pickle(file, entries.getValue(table)).load()
            val network = requireNotNull(root.entry("network") as? PickleValue.Dict) { "The checkpoint has no network" }
            val tensors = HashMap<String, FloatArray>()
            for ((name, value) in network.items) {
                val tensor = value as? PickleValue.Tensor ?: continue
                val storage = requireNotNull(entries["${folder}data/${tensor.storage}"]) {
                    "The checkpoint lacks the numbers of ${name.text()}"
                }
                val count = tensor.shape.fold(1) { product, side -> product * side }
                require(4 * (tensor.offset + count) <= storage.last - storage.first + 1) { "The numbers of $name are cut short" }
                tensors[name.text()] = FloatArray(count) { Float.fromBits(file.int(storage.first + 4 * (tensor.offset + it))) }
            }
            val config = (root.entry("config") as? PickleValue.Dict)?.items
                ?.firstOrNull { it.first.text() == "network" }?.second as? PickleValue.Dict
            fun setting(name: String): PickleValue? = config?.items?.firstOrNull { it.first.text() == name }?.second
            return OptimizerWeights(
                width = (setting("width") as? PickleValue.Whole)?.value?.toInt() ?: tensors.getValue("output_norm.weight").size,
                depth = (setting("depth") as? PickleValue.Whole)?.value?.toInt() ?: 1,
                initialScale = (setting("initial_scale") as? PickleValue.Real)?.value ?: 1e-4,
                tensors = tensors,
            )
        }

        private fun PickleValue.entry(name: String): PickleValue? =
            (this as? PickleValue.Dict)?.items?.firstOrNull { it.first.text() == name }?.second

        private fun PickleValue.text(): String = (this as? PickleValue.Text)?.value ?: ""
    }
}

internal fun ByteArray.short(at: Int): Int = (this[at].toInt() and 0xFF) or ((this[at + 1].toInt() and 0xFF) shl 8)

internal fun ByteArray.int(at: Int): Int = short(at) or (short(at + 2) shl 16)

/** The files of a zip archive that are stored without compression, by name, as ranges of bytes of the archive. */
internal class StoredZip(file: ByteArray) {
    val entries: Map<String, IntRange>

    init {
        var end = file.size - 22
        while (end >= 0 && file.int(end) != END_OF_DIRECTORY) end--
        require(end >= 0) { "Not a zip archive" }
        val count = file.short(end + 10)
        var at = file.int(end + 16)
        require(count != 0xFFFF && at != -1) { "Zip archives over 4 GB are not read" }
        val found = HashMap<String, IntRange>()
        repeat(count) {
            require(file.int(at) == DIRECTORY_ENTRY) { "The zip archive's directory is damaged" }
            val method = file.short(at + 10)
            val size = file.int(at + 24)
            val nameLength = file.short(at + 28)
            val local = file.int(at + 42)
            val name = file.decodeToString(at + 46, at + 46 + nameLength)
            if (method == 0) {
                val data = local + 30 + file.short(local + 26) + file.short(local + 28)
                found[name] = data until data + size
            }
            at += 46 + nameLength + file.short(at + 30) + file.short(at + 32)
        }
        entries = found
    }

    private companion object {
        const val END_OF_DIRECTORY = 0x06054b50
        const val DIRECTORY_ENTRY = 0x02014b50
    }
}

internal sealed interface PickleValue {
    data class Whole(val value: Long) : PickleValue

    data class Real(val value: Double) : PickleValue

    data class Text(val value: String) : PickleValue

    data class Flag(val value: Boolean) : PickleValue

    data object Nothing : PickleValue

    data object Mark : PickleValue

    class Items(val items: List<PickleValue>) : PickleValue

    class Dict(val items: MutableList<Pair<PickleValue, PickleValue>> = ArrayList()) : PickleValue

    /** A Python object named but not built, such as a class. */
    data class Named(val name: String) : PickleValue

    /** A tensor's place: the file of its numbers, where they start in it, and its shape. */
    class Tensor(val storage: String, val offset: Int, val shape: List<Int>) : PickleValue
}

/**
 * Reads the part of Python's pickle format that a checkpoint's table of tensors uses. It builds data only: a class named
 * in the file is recorded by name and never run.
 */
internal class Pickle(private val file: ByteArray, private val range: IntRange) {
    private var at = range.first
    private val stack = ArrayList<PickleValue>()
    private val memo = HashMap<Int, PickleValue>()

    fun load(): PickleValue {
        while (at <= range.last) {
            when (val op = file[at++].toInt() and 0xFF) {
                0x80 -> at++
                0x95 -> at += 8
                '}'.code -> stack.add(PickleValue.Dict())
                ')'.code -> stack.add(PickleValue.Items(emptyList()))
                ']'.code -> stack.add(PickleValue.Items(emptyList()))
                '('.code -> stack.add(PickleValue.Mark)
                'N'.code -> stack.add(PickleValue.Nothing)
                0x88 -> stack.add(PickleValue.Flag(true))
                0x89 -> stack.add(PickleValue.Flag(false))
                'K'.code -> stack.add(PickleValue.Whole((file[at++].toInt() and 0xFF).toLong()))
                'M'.code -> stack.add(PickleValue.Whole(file.short(at).toLong())).also { at += 2 }
                'J'.code -> stack.add(PickleValue.Whole(file.int(at).toLong())).also { at += 4 }
                'G'.code -> stack.add(PickleValue.Real(bigEndianDouble())).also { at += 8 }
                'X'.code -> text(file.int(at), 4)
                0x8c -> text(file[at].toInt() and 0xFF, 1)
                'c'.code -> stack.add(PickleValue.Named(line() + "." + line()))
                'q'.code -> memo[file[at++].toInt() and 0xFF] = stack.last()
                'r'.code -> memo[file.int(at)] = stack.last().also { at += 4 }
                0x94 -> memo[memo.size] = stack.last()
                'h'.code -> stack.add(memo.getValue(file[at++].toInt() and 0xFF))
                'j'.code -> stack.add(memo.getValue(file.int(at))).also { at += 4 }
                't'.code -> stack.add(PickleValue.Items(sinceMark()))
                0x85 -> stack.add(PickleValue.Items(take(1)))
                0x86 -> stack.add(PickleValue.Items(take(2)))
                0x87 -> stack.add(PickleValue.Items(take(3)))
                'Q'.code -> stack.add(storage(stack.removeLast()))
                'R'.code -> {
                    val arguments = stack.removeLast() as PickleValue.Items
                    stack.add(call(stack.removeLast() as PickleValue.Named, arguments.items))
                }
                's'.code -> {
                    val pair = take(2)
                    (stack.last() as? PickleValue.Dict)?.items?.add(pair[0] to pair[1])
                }
                'u'.code -> {
                    val pairs = sinceMark()
                    val dict = stack.last() as? PickleValue.Dict
                    for (i in pairs.indices step 2) dict?.items?.add(pairs[i] to pairs[i + 1])
                }
                'b'.code -> stack.removeLast()
                '.'.code -> return stack.last()
                else -> throw IllegalArgumentException("The checkpoint's table uses pickle code $op, which is not read")
            }
        }
        throw IllegalArgumentException("The checkpoint's table has no end")
    }

    private fun text(length: Int, prefix: Int) {
        at += prefix
        stack.add(PickleValue.Text(file.decodeToString(at, at + length)))
        at += length
    }

    private fun line(): String {
        val start = at
        while (file[at] != '\n'.code.toByte()) at++
        return file.decodeToString(start, at++)
    }

    private fun bigEndianDouble(): Double {
        var bits = 0L
        for (i in 0 until 8) bits = (bits shl 8) or (file[at + i].toLong() and 0xFF)
        return Double.fromBits(bits)
    }

    private fun take(count: Int): List<PickleValue> {
        val items = ArrayList(stack.subList(stack.size - count, stack.size))
        repeat(count) { stack.removeLast() }
        return items
    }

    private fun sinceMark(): List<PickleValue> {
        val mark = stack.lastIndexOf(PickleValue.Mark)
        val items = ArrayList(stack.subList(mark + 1, stack.size))
        while (stack.size > mark) stack.removeLast()
        return items
    }

    /** `('storage', type, key, device, count)` names the file that holds a tensor's numbers. */
    private fun storage(id: PickleValue): PickleValue {
        val parts = (id as PickleValue.Items).items
        val type = (parts[1] as? PickleValue.Named)?.name
        require(type == "torch.FloatStorage") { "The checkpoint holds $type, and only 32-bit floats are read" }
        return PickleValue.Text((parts[2] as PickleValue.Text).value)
    }

    private fun call(function: PickleValue.Named, arguments: List<PickleValue>): PickleValue = when (function.name) {
        "collections.OrderedDict" -> PickleValue.Dict()
        "torch._utils._rebuild_tensor_v2" -> PickleValue.Tensor(
            storage = (arguments[0] as PickleValue.Text).value,
            offset = (arguments[1] as PickleValue.Whole).value.toInt(),
            shape = (arguments[2] as PickleValue.Items).items.map { (it as PickleValue.Whole).value.toInt() },
        )
        else -> throw IllegalArgumentException("The checkpoint's table calls ${function.name}, which is not read")
    }
}
