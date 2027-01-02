package com.isycat.nedo.sim

/**
 * A coarser cloth made from nothing but which vertices of the cloth are [graph]'s neighbours: about every fourth vertex is a middle, no two of which are
 * neighbours, and every other vertex lies between the middles next to it.
 *
 * @property count how many middles there are.
 * @property neighbours the middles around each, itself among them: those at most two edges of the cloth away.
 * @property from three middles for each vertex of the cloth, which it goes with.
 * @property weights how much it goes with each of them, one in all.
 */
public class CoarseLevel(graph: IntRows) {
    public val count: Int
    public val neighbours: IntRows
    public val from: IntArray = IntArray(MOST * graph.rowCount)
    public val weights: DoubleArray = DoubleArray(MOST * graph.rowCount)

    init {
        val cloth = graph.rowCount
        val number = IntArray(cloth) { -1 }
        val covered = BooleanArray(cloth)
        val middles = IntArrayBuilder()
        val waiting = ArrayDeque<Int>()
        fun around(v: Int) = (graph.start[v] until graph.start[v + 1]).asSequence().map { graph.items[it] }.filter { it != v }
        // From one middle to those just out of its reach, so that they lie evenly.
        for (first in 0 until cloth) {
            waiting.add(first)
            while (waiting.isNotEmpty()) {
                val v = waiting.removeFirst()
                if (covered[v]) continue
                number[v] = middles.size
                middles.add(v)
                covered[v] = true
                around(v).forEach { covered[it] = true }
                around(v).flatMap(::around).filterTo(waiting) { !covered[it] }
            }
        }
        count = middles.size
        for (v in 0 until cloth) {
            val beside = if (number[v] >= 0) listOf(number[v]) else around(v).map { number[it] }.filter { it >= 0 }.take(MOST).toList()
            for (place in 0 until MOST) {
                from[MOST * v + place] = beside.getOrElse(place) { beside[0] }
                weights[MOST * v + place] = if (place < beside.size) 1.0 / beside.size else 0.0
            }
        }
        val rows = IntArrayBuilder()
        val items = IntArrayBuilder()
        for (v in 0 until cloth) {
            if (number[v] < 0) continue
            (around(v).flatMap(::around) + v).map { number[it] }.filter { it >= 0 }.distinct().forEach {
                rows.add(number[v])
                items.add(it)
            }
        }
        neighbours = IntRows.of(count, rows, items)
    }

    public companion object {
        /** With how many middles a vertex goes at most. */
        public const val MOST: Int = 3
    }
}
