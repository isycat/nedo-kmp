package com.isycat.nedo.sim

import kotlin.math.sqrt

/**
 * The cloth values of the NeDO reference: one isotropic membrane and one hinge stiffness for the whole mesh.
 *
 * @property density mass per area, kg/m².
 * @property shear the membrane's shear stiffness, N/m, `tri_ke` in the reference.
 * @property area the membrane's resistance to change of area, N/m, `tri_ka` in the reference.
 * @property bend the bending stiffness per length of hinge, N, `edge_ke` in the reference.
 */
public data class ClothMaterial(val density: Double = 0.2, val shear: Double = 10.0, val area: Double = 20.0, val bend: Double = 1e-3)

/**
 * Cloth as the solver sees it: connectivity, the rest shape of every triangle and hinge, masses and constraints.
 *
 * A triangle's rest shape is its own, not its vertices': a vertex on a welded seam has one position in space and a
 * different place in the pattern of each piece it joins.
 *
 * @property restInverse four numbers per triangle, the inverse of its 2x2 rest edge matrix, by rows.
 * @property faceArea rest area of each triangle, m².
 * @property faceShear the shear stiffness of each triangle, N/m.
 * @property faceBulk the area stiffness plus the shear stiffness of each triangle, N/m.
 * @property hingeWeight bending stiffness times rest length of each hinge, N·m.
 * @property hingeRestAngle the fold angle at which each hinge is relaxed, radians. Zero is flat.
 * @property mass mass of each vertex, kg.
 * @property pinned vertices whose position is set from outside and never solved.
 * @property stays what keeps vertices at a height along a line, when anything does.
 */
public class ClothModel(
    public val topology: Topology,
    public val restInverse: DoubleArray,
    public val faceArea: DoubleArray,
    public val faceShear: DoubleArray,
    public val faceBulk: DoubleArray,
    public val hingeWeight: DoubleArray,
    public val hingeRestAngle: DoubleArray,
    public val mass: DoubleArray,
    public val pinned: BooleanArray,
    public val stitches: Stitches = Stitches.NONE,
    public val stays: Stays = Stays.NONE,
) {
    public val vertexCount: Int get() = topology.vertexCount

    init {
        require(restInverse.size == 4 * topology.faceCount && faceArea.size == topology.faceCount)
        require(faceShear.size == topology.faceCount && faceBulk.size == topology.faceCount)
        require(hingeWeight.size == topology.hingeCount && hingeRestAngle.size == topology.hingeCount)
        require(mass.size == vertexCount && pinned.size == vertexCount)
        require(stays.count == 0 || stays.count == vertexCount)
    }

    /** The vertices each vertex exchanges messages with in the optimizer: its edge neighbours and itself. */
    public val graph: IntRows by lazy { IntRows.neighbours(vertexCount, topology.edges) }

    public companion object {
        /**
         * A model whose rest shape is the mesh [rest] itself, three coordinates per vertex, as the NeDO reference builds it.
         *
         * @throws IllegalArgumentException when a rest triangle has no area.
         */
        public fun ofRestMesh(
            rest: DoubleArray,
            faces: IntArray,
            material: ClothMaterial = ClothMaterial(),
            pinned: BooleanArray? = null,
            stitches: Stitches = Stitches.NONE,
            stays: Stays = Stays.NONE,
        ): ClothModel {
            val vertexCount = rest.size / 3
            val topology = Topology.of(vertexCount, faces)
            val faceCount = topology.faceCount
            val restInverse = DoubleArray(4 * faceCount)
            val faceArea = DoubleArray(faceCount)
            val mass = DoubleArray(vertexCount)
            for (f in 0 until faceCount) {
                val i = 3 * faces[3 * f]
                val j = 3 * faces[3 * f + 1]
                val k = 3 * faces[3 * f + 2]
                val ax = rest[j] - rest[i]
                val ay = rest[j + 1] - rest[i + 1]
                val az = rest[j + 2] - rest[i + 2]
                val bx = rest[k] - rest[i]
                val by = rest[k + 1] - rest[i + 1]
                val bz = rest[k + 2] - rest[i + 2]
                val cx = ay * bz - az * by
                val cy = az * bx - ax * bz
                val cz = ax * by - ay * bx
                val twiceArea = sqrt(cx * cx + cy * cy + cz * cz)
                require(twiceArea > 2e-12) { "rest triangle $f has no area" }
                // The triangle in its own plane: the first edge along x.
                val length = sqrt(ax * ax + ay * ay + az * az)
                val m00 = length
                val m01 = (ax * bx + ay * by + az * bz) / length
                val m11 = twiceArea / length
                restInverse.setRestShape(f, m00, m01, 0.0, m11)
                faceArea[f] = 0.5 * twiceArea
                val share = material.density * faceArea[f] / 3
                mass[faces[3 * f]] += share
                mass[faces[3 * f + 1]] += share
                mass[faces[3 * f + 2]] += share
            }
            val hingeWeight = DoubleArray(topology.hingeCount) { h ->
                val a = 3 * topology.hinges[4 * h + 2]
                val b = 3 * topology.hinges[4 * h + 3]
                val dx = rest[b] - rest[a]
                val dy = rest[b + 1] - rest[a + 1]
                val dz = rest[b + 2] - rest[a + 2]
                material.bend * sqrt(dx * dx + dy * dy + dz * dz)
            }
            return ClothModel(
                topology = topology,
                restInverse = restInverse,
                faceArea = faceArea,
                faceShear = DoubleArray(faceCount) { material.shear },
                faceBulk = DoubleArray(faceCount) { material.area + material.shear },
                hingeWeight = hingeWeight,
                hingeRestAngle = DoubleArray(topology.hingeCount),
                mass = mass,
                pinned = pinned?.copyOf() ?: BooleanArray(vertexCount),
                stitches = stitches,
                stays = stays,
            )
        }

        /**
         * A model of cloth cut from a flat pattern: each triangle's rest shape is given by where its three corners lie
         * in the pattern, so that a seam's two sides can meet in one vertex and still each keep their own shape.
         *
         * @param corners six numbers per triangle: the pattern coordinates of its three corners, anticlockwise, m.
         * @param stays makes what stays the cloth in place, when anything does, from the mass of each vertex.
         * @throws IllegalArgumentException when a triangle has no area in the pattern or is given clockwise.
         */
        public fun ofFlat(
            vertexCount: Int,
            faces: IntArray,
            corners: DoubleArray,
            material: ClothMaterial = ClothMaterial(),
            stitches: Stitches = Stitches.NONE,
            stays: (DoubleArray) -> Stays = { Stays.NONE },
        ): ClothModel {
            val topology = Topology.of(vertexCount, faces)
            val faceCount = topology.faceCount
            require(corners.size == 6 * faceCount) { "${corners.size} corner coordinates were given for $faceCount triangles" }
            val restInverse = DoubleArray(4 * faceCount)
            val faceArea = DoubleArray(faceCount)
            val mass = DoubleArray(vertexCount)
            val lengths = HashMap<Long, Double>()
            val uses = HashMap<Long, Int>()
            for (f in 0 until faceCount) {
                val m00 = corners[6 * f + 2] - corners[6 * f]
                val m10 = corners[6 * f + 3] - corners[6 * f + 1]
                val m01 = corners[6 * f + 4] - corners[6 * f]
                val m11 = corners[6 * f + 5] - corners[6 * f + 1]
                val twiceArea = m00 * m11 - m01 * m10
                require(twiceArea > 2e-12) { "triangle $f has no area in the pattern, or its corners run clockwise" }
                restInverse.setRestShape(f, m00, m01, m10, m11)
                faceArea[f] = 0.5 * twiceArea
                for (k in 0 until 3) {
                    val a = faces[3 * f + k]
                    val b = faces[3 * f + (k + 1) % 3]
                    mass[a] += material.density * faceArea[f] / 3
                    val du = corners[6 * f + 2 * ((k + 1) % 3)] - corners[6 * f + 2 * k]
                    val dv = corners[6 * f + 2 * ((k + 1) % 3) + 1] - corners[6 * f + 2 * k + 1]
                    val key = minOf(a, b).toLong() shl 32 or maxOf(a, b).toLong()
                    lengths[key] = (lengths[key] ?: 0.0) + sqrt(du * du + dv * dv)
                    uses[key] = (uses[key] ?: 0) + 1
                }
            }
            // A seam's edge has a length in each of the two pieces it joins: a hinge across it takes their mean.
            val hingeWeight = DoubleArray(topology.hingeCount) { h ->
                val a = topology.hinges[4 * h + 2]
                val b = topology.hinges[4 * h + 3]
                val key = minOf(a, b).toLong() shl 32 or maxOf(a, b).toLong()
                material.bend * lengths.getValue(key) / uses.getValue(key)
            }
            return ClothModel(
                topology = topology,
                restInverse = restInverse,
                faceArea = faceArea,
                faceShear = DoubleArray(faceCount) { material.shear },
                faceBulk = DoubleArray(faceCount) { material.area + material.shear },
                hingeWeight = hingeWeight,
                hingeRestAngle = DoubleArray(topology.hingeCount),
                mass = mass,
                pinned = BooleanArray(vertexCount),
                stitches = stitches,
                stays = stays(mass),
            )
        }
    }
}

/** Stores, in an array of rest shapes, the inverse of the rest edge matrix `[[m00, m01], [m10, m11]]` of triangle [face]. */
internal fun DoubleArray.setRestShape(face: Int, m00: Double, m01: Double, m10: Double, m11: Double) {
    val determinant = m00 * m11 - m01 * m10
    this[4 * face] = m11 / determinant
    this[4 * face + 1] = -m01 / determinant
    this[4 * face + 2] = -m10 / determinant
    this[4 * face + 3] = m00 / determinant
}

/**
 * Threads that pull a vertex onto a point of an edge: `x[i]` onto `x[j] + ratio * (x[k] - x[j])`.
 * A ratio of zero pulls two vertices together, which is how a seam closes.
 *
 * A thread pulls only while it is longer than its rest length, and never pushes. Its pull grows with its stretch up
 * to [limit] and no further, so a seam that starts wide open is drawn closed steadily and never yanked.
 *
 * @property indices three vertex indices per stitch: i, j, k.
 * @property ratio where on the edge j-k each stitch ends, from 0 to 1.
 * @property stiffness N/m.
 * @property rest the length below which each stitch is slack, m. Zero pulls its ends together.
 * @property limit the hardest a thread pulls, N.
 */
public class Stitches(
    public val indices: IntArray,
    public val ratio: DoubleArray,
    public var stiffness: Double,
    public val rest: DoubleArray = DoubleArray(ratio.size),
    public var limit: Double = Double.POSITIVE_INFINITY,
) {
    public val count: Int get() = ratio.size

    init {
        require(indices.size == 3 * ratio.size && rest.size == ratio.size)
    }

    public companion object {
        public val NONE: Stitches = Stitches(IntArray(0), DoubleArray(0), 0.0)

        /** Stitches that pull the two vertices of each pair of [pairs] together. */
        public fun between(pairs: IntArray, stiffness: Double, limit: Double = Double.POSITIVE_INFINITY): Stitches {
            val indices = IntArray(3 * (pairs.size / 2))
            for (k in 0 until pairs.size / 2) {
                indices[3 * k] = pairs[2 * k]
                indices[3 * k + 1] = pairs[2 * k + 1]
                indices[3 * k + 2] = pairs[2 * k + 1]
            }
            return Stitches(indices, DoubleArray(pairs.size / 2), stiffness, limit = limit)
        }
    }
}
