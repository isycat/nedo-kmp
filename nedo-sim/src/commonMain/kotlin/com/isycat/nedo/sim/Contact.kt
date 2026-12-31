package com.isycat.nedo.sim

/**
 * The triangles and edges that contact is tested between: the cloth's first, then those of any collider, such as a body.
 * Collider vertices follow the cloth's, and are moved from outside, never solved.
 */
public class CollisionMesh(
    public val vertexCount: Int,
    public val clothVertexCount: Int,
    public val faces: IntArray,
    public val clothFaceCount: Int,
    public val edges: IntArray,
    public val clothEdgeCount: Int,
) {
    public val faceCount: Int get() = faces.size / 3
    public val edgeCount: Int get() = edges.size / 2

    public companion object {
        /** Cloth alone. */
        public fun of(cloth: Topology): CollisionMesh =
            CollisionMesh(cloth.vertexCount, cloth.vertexCount, cloth.faces, cloth.faceCount, cloth.edges, cloth.edgeCount)

        /** Cloth and a collider, whose vertices are numbered after the cloth's. */
        public fun of(cloth: Topology, collider: Topology): CollisionMesh {
            val shift = cloth.vertexCount
            return CollisionMesh(
                vertexCount = cloth.vertexCount + collider.vertexCount,
                clothVertexCount = cloth.vertexCount,
                faces = cloth.faces + IntArray(collider.faces.size) { collider.faces[it] + shift },
                clothFaceCount = cloth.faceCount,
                edges = cloth.edges + IntArray(collider.edges.size) { collider.edges[it] + shift },
                clothEdgeCount = cloth.edgeCount,
            )
        }
    }
}

/**
 * Pairs of primitives close enough to touch soon: vertices against triangles, and edges against edges.
 * The arrays are longer than the counts, so that a new search reuses them.
 *
 * Every pair listed is kept from passing through each other by [Truncation]. Only the pairs marked as pushing also
 * take part in the contact energy: neighbours in the mesh must not cross, but pushing them apart would crumple the cloth.
 */
public class ContactPairs {
    public var vertex: IntArray = IntArray(0)
        private set
    public var face: IntArray = IntArray(0)
        private set
    public var vertexFacePushes: BooleanArray = BooleanArray(0)
        private set
    public var vertexFaceCount: Int = 0
        private set
    public var firstEdge: IntArray = IntArray(0)
        private set
    public var secondEdge: IntArray = IntArray(0)
        private set
    public var edgeEdgePushes: BooleanArray = BooleanArray(0)
        private set
    public var edgeEdgeCount: Int = 0
        private set

    /**
     * Three numbers per pair, the vertex and triangle pairs first: how far along the contact the pair had already
     * given when the step began, which friction adds to the sliding of the step. Zero unless [Physics.frictionHolds].
     */
    public var held: DoubleArray = DoubleArray(0)
        private set

    internal fun clear() {
        vertexFaceCount = 0
        edgeEdgeCount = 0
    }

    /** A number that names pair [p] whatever place it has in the list. */
    internal fun key(p: Int): Long {
        val row = p - vertexFaceCount
        return if (row <
            0
        ) {
            vertex[p].toLong() shl KEY_BITS or face[p].toLong()
        } else {
            EDGES or (firstEdge[row].toLong() shl KEY_BITS) or
                secondEdge[row].toLong()
        }
    }

    /** Sets what every pair has given from [holds], once a search has listed the pairs anew. */
    internal fun take(holds: PairHolds) {
        val count = vertexFaceCount + edgeEdgeCount
        if (held.size < 3 * count) held = DoubleArray(3 * maxOf(count, 2 * (held.size / 3)))
        for (p in 0 until count) holds.give(key(p), held, 3 * p)
    }

    private companion object {
        const val KEY_BITS = 31
        const val EDGES = 1L shl 62
    }

    internal fun addVertexFace(v: Int, f: Int, pushes: Boolean = true) {
        if (vertexFaceCount == vertex.size) {
            val size = maxOf(64, vertexFaceCount * 2)
            vertex = vertex.copyOf(size)
            face = face.copyOf(size)
            vertexFacePushes = vertexFacePushes.copyOf(size)
        }
        vertex[vertexFaceCount] = v
        face[vertexFaceCount] = f
        vertexFacePushes[vertexFaceCount++] = pushes
    }

    internal fun addEdgeEdge(a: Int, b: Int, pushes: Boolean = true) {
        if (edgeEdgeCount == firstEdge.size) {
            val size = maxOf(64, edgeEdgeCount * 2)
            firstEdge = firstEdge.copyOf(size)
            secondEdge = secondEdge.copyOf(size)
            edgeEdgePushes = edgeEdgePushes.copyOf(size)
        }
        firstEdge[edgeEdgeCount] = a
        secondEdge[edgeEdgeCount] = b
        edgeEdgePushes[edgeEdgeCount++] = pushes
    }
}

/**
 * For each cloth vertex, the nearest point of each collider part, as a plane the vertex is pushed away from.
 *
 * @property parts how many planes each vertex has.
 * @property points three coordinates per plane: the nearest point on the collider.
 * @property displacement three coordinates per plane: how far that point of the collider moves during the step.
 * @property normals three coordinates per plane: the unit direction away from the collider.
 * @property held three coordinates per plane: how far along the collider the contact had already given when the step
 * began, which friction adds to the sliding of the step. Zero unless [Physics.frictionHolds].
 */
public class BodyPlanes(public val vertexCount: Int, public val parts: Int) {
    public val points: DoubleArray = DoubleArray(3 * vertexCount * parts)
    public val displacement: DoubleArray = DoubleArray(3 * vertexCount * parts)
    public val normals: DoubleArray = DoubleArray(3 * vertexCount * parts)
    public val held: DoubleArray = DoubleArray(3 * vertexCount * parts)
}

/**
 * What stays fixed while one time step is solved.
 *
 * @property inertial where each cloth vertex would go by its velocity alone, three coordinates each.
 * @property current positions of every vertex of the collision mesh at the start of the step, which friction measures
 * sliding from.
 * @property planes the collider as seen from each cloth vertex, when there is one.
 * @property pairs the primitives close enough to touch, when contact between them is on.
 */
public class StepFrame(
    public val inertial: DoubleArray,
    public val current: DoubleArray,
    public var planes: BodyPlanes? = null,
    public var pairs: ContactPairs? = null,
)

/** What each pair in contact has given, kept by the pair's key from one search of the contacts to the next. */
internal class PairHolds {
    private val slots = HashMap<Long, Int>()
    private var values = DoubleArray(0)

    fun clear() {
        slots.clear()
    }

    /** Keeps the three numbers of [held] from [at] for the pair named [key], unless they are all zero. */
    fun keep(key: Long, held: DoubleArray, at: Int) {
        if (held[at] == 0.0 && held[at + 1] == 0.0 && held[at + 2] == 0.0) return
        val slot = 3 * slots.size
        if (slot + 3 > values.size) values = values.copyOf(maxOf(2 * values.size, slot + 3))
        slots[key] = slot
        held.copyInto(values, slot, at, at + 3)
    }

    /** Writes what the pair named [key] has given to [held] from [at]: zero when nothing was kept for it. */
    fun give(key: Long, held: DoubleArray, at: Int) {
        val slot = slots[key]
        if (slot == null) held.fill(0.0, at, at + 3) else values.copyInto(held, at, slot, slot + 3)
    }
}
