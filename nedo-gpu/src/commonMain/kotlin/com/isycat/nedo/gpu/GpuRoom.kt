package com.isycat.nedo.gpu

/**
 * Makes room on the GPU for what the last look at the cloth found too little room for, so that cloth piling up
 * costs memory and not the simulation. Lists of pairs and of the grid's entries are made twice what a failed search
 * needed, and the tables of what touching pairs have given to friction four times what they hold once they are
 * more than half full. Each costs O(its size), and growing by a factor keeps the cost of all of it within a
 * constant times the largest.
 *
 * A step that met a failed search has moved nothing and left what friction holds as it was, and the optimizer is given back
 * what it remembered before, so taking it again once there is room is taking it for the first time.
 *
 * @param found what [GpuSolver.searched] read after the last steps recorded.
 * @param failed how many of the steps recorded met a list with no room, and so were not taken.
 * @return why this GPU can not hold what is needed, or null when the cloth may go on.
 */
internal fun GpuSolver.makeRoom(found: Searched, failed: Int): String? {
    if (found.failure != null) {
        return search.grow().also {
            if (it == null) {
                pairs.retake(failed)
                optimizer.recall(previousVelocity, previousVelocity.bytes - optimizer.remembered)
                coarse?.recall()
            }
        }
    }
    search.fit()
    return if (hasRoom(found)) null else pairs.grow(found.holding + found.forgotten, again = found.forgotten > 0)
}

/** Whether there was room for all that the look at the cloth [found]. If so, [makeRoom] may be called with steps under way. */
internal fun GpuSolver.hasRoom(found: Searched): Boolean =
    found.failure == null && found.forgotten == 0 && GpuPairs.FULLEST * found.holding.toLong() <= pairs.places
