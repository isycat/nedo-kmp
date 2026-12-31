package com.isycat.nedo.sim

import kotlin.math.atan2
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * The energy one time step minimises, and its gradient: inertia, gravity, the membrane, bending, contact with the body
 * and with other cloth, friction and stitches.
 *
 * This is the reference backend. It computes in 64-bit floats, so that its gradient can be checked against differences
 * of its own value. Membrane, bending, contact and friction follow the NeDO reference (`nedo/energy/kernels.py` and
 * `contact.py`, Apache 2.0, see third-party/nedo): a Neo-Hookean membrane, a hinge angle energy, a cubic contact penalty
 * and a smoothed Coulomb friction. As in the reference, friction's gradient takes the contact load and direction as
 * given, so with friction on the gradient is a force, not the exact derivative of the value.
 *
 * One evaluation costs O(V + F + H + P) for V vertices, F faces, H hinges and P contact pairs.
 */
public class ClothEnergy(public val model: ClothModel, public val physics: Physics, public val mesh: CollisionMesh) {
    /** Stiffness of the penalty between cloth and collider primitives beyond the per-vertex planes. Zero turns it off. */
    public var pairContactStiffness: Double = 0.0

    private val closest = Closest(physics.edgeEpsilon)
    private val friction = Friction()
    private val slide = friction.slide
    private val normal = friction.normal
    private val slip = friction.gradient
    private val lag = FrictionLag()

    /**
     * How friction is taken. The solver records it where an iteration starts and replays it wherever an optimizer
     * looks from there. Replayed, each contact's friction is a spring along the contact as it was recorded, as
     * stiff as makes it pull exactly as hard as friction did there. That is a true energy, whose gradient is its
     * derivative and whose curvature never vanishes, which Newton's method needs: true friction pulls equally hard
     * however far cloth slides, so a Newton step along it has no length. Where the iterations converge the spring
     * and friction pull alike, so the solved step is the reference's.
     */
    internal var frictionLag: Lag = Lag.NONE

    /**
     * The value of the energy at [x], in joules. With [gradient], its derivative by every cloth coordinate is written
     * there, and collider coordinates receive what contact puts on them. With [terms], its nine parts are written
     * there in the order of [Term].
     *
     * @param x positions of every vertex of [mesh], three coordinates each.
     */
    public fun evaluate(x: DoubleArray, step: StepFrame, gradient: DoubleArray? = null, terms: DoubleArray? = null): Double {
        gradient?.fill(0.0)
        val parts = terms ?: DoubleArray(Term.COUNT)
        parts.fill(0.0)
        vertexTerms(x, step, gradient, parts)
        stretching(x, gradient, parts)
        bending(x, gradient, parts)
        step.pairs?.let { pairContact(x, step.current, it, gradient, parts) }
        stitching(x, gradient, parts)
        // Stays are threads too, and are counted with the stitches.
        parts[Term.STITCH] += model.stays.energy(x, gradient)
        return parts.sum()
    }

    /**
     * About how stiffly each cloth vertex is held at [x]: the size of its own entry in the energy's second derivative,
     * N/m, written to [out], one number per vertex. Inertia, the membrane, taut stitches and contact that is pushing
     * are counted; bending, which is far softer, is not. It is an estimate for scaling a linear solve, good to a small
     * factor, and always positive.
     */
    public fun stiffness(x: DoubleArray, step: StepFrame, out: DoubleArray) {
        val epsilon = physics.frictionSpeed * physics.dt
        for (v in 0 until model.vertexCount) {
            out[v] = model.mass[v] / (physics.dt * physics.dt)
            val planes = step.planes ?: continue
            for (part in 0 until planes.parts) {
                val p = 3 * (v * planes.parts + part)
                val gap = (0 until 3).sumOf { (x[3 * v + it] - planes.points[p + it]) * planes.normals[p + it] }
                val penetration = max(physics.bodyContactRadius - gap, 0.0)
                val load = physics.bodyContactStiffness * (penetration / physics.bodyContactRadius) * penetration
                out[v] +=
                    2.0 * physics.bodyContactStiffness * penetration / physics.bodyContactRadius + physics.bodyFriction * load / epsilon
            }
        }
        for (f in 0 until model.topology.faceCount) {
            val d00 = model.restInverse[4 * f]
            val d01 = model.restInverse[4 * f + 1]
            val d10 = model.restInverse[4 * f + 2]
            val d11 = model.restInverse[4 * f + 3]
            val hold = model.faceArea[f] * (model.faceShear[f] + model.faceBulk[f])
            out[model.topology.faces[3 * f]] += hold * ((d00 + d10) * (d00 + d10) + (d01 + d11) * (d01 + d11))
            out[model.topology.faces[3 * f + 1]] += hold * (d00 * d00 + d01 * d01)
            out[model.topology.faces[3 * f + 2]] += hold * (d10 * d10 + d11 * d11)
        }
        val stitches = model.stitches
        for (row in 0 until stitches.count) {
            val r = stitches.ratio[row]
            out[stitches.indices[3 * row]] += stitches.stiffness
            out[stitches.indices[3 * row + 1]] += (1.0 - r) * (1.0 - r) * stitches.stiffness
            out[stitches.indices[3 * row + 2]] += r * r * stitches.stiffness
        }
        model.stays.stiffness(x, out)
        step.pairs?.let { pairStiffness(x, it, out, epsilon) }
    }

    private fun pairStiffness(x: DoubleArray, pairs: ContactPairs, out: DoubleArray, epsilon: Double) {
        val cloth = mesh.clothVertexCount
        for (p in 0 until pairs.vertexFaceCount + pairs.edgeEdgeCount) {
            if (!pushing(x, pairs, p)) continue
            val betweenCloth = ids.all { it < cloth }
            val radius = if (betweenCloth) physics.clothContactRadius else physics.bodyContactRadius
            val stiffness = if (betweenCloth) physics.clothContactStiffness else pairContactStiffness
            val penetration = radius - sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
            if (penetration <= 0.0 || stiffness <= 0.0) continue
            val load = stiffness * (penetration / radius) * penetration
            val hold =
                2.0 * stiffness * penetration / radius +
                    (if (betweenCloth) physics.clothFriction else physics.bodyFriction) * load / epsilon
            for (corner in 0 until 4) {
                if (ids[corner] < cloth) out[ids[corner]] += weights[corner] * weights[corner] * hold
            }
        }
    }

    /**
     * Carries what each contact has given over to the next step, once a step has ended at [x]. A contact that has
     * given less than the sliding distance keeps all of it, so the friction that held it goes on holding it. One
     * that has slid further keeps the sliding distance, in the direction it slid. One that has parted keeps nothing.
     * This is what makes friction hold resting cloth rather than slow it.
     */
    internal fun hold(x: DoubleArray, step: StepFrame) {
        val epsilon = physics.frictionSpeed * physics.dt
        step.planes?.let { holdPlanes(x, step.current, it, epsilon) }
        step.pairs?.let { holdPairs(x, step.current, it, epsilon) }
    }

    private fun holdPlanes(x: DoubleArray, current: DoubleArray, planes: BodyPlanes, epsilon: Double) {
        val held = planes.held
        for (plane in 0 until model.vertexCount * planes.parts) {
            val i = 3 * (plane / planes.parts)
            val p = 3 * plane
            var gap = 0.0
            for (axis in 0 until 3) {
                normal[axis] = planes.normals[p + axis]
                slide[axis] = held[p + axis] + x[i + axis] - current[i + axis] - planes.displacement[p + axis]
                gap += (x[i + axis] - planes.points[p + axis]) * normal[axis]
            }
            keepSlide(held, p, if (gap < physics.bodyContactRadius) epsilon else 0.0)
        }
    }

    private fun holdPairs(x: DoubleArray, current: DoubleArray, pairs: ContactPairs, epsilon: Double) {
        for (p in 0 until pairs.vertexFaceCount + pairs.edgeEdgeCount) {
            val load = if (pushing(x, pairs, p)) pairLoad() else 0.0
            if (load > 0.0) slideOf(x, current, pairs.held, 3 * p)
            keepSlide(pairs.held, 3 * p, if (load > 0.0) epsilon else 0.0)
        }
    }

    /** Writes to [held] from [at] the part of [slide] that lies along the contact, cut to no longer than [most]. */
    private fun keepSlide(held: DoubleArray, at: Int, most: Double) {
        if (most == 0.0) {
            held.fill(0.0, at, at + 3)
            return
        }
        val along = slide[0] * normal[0] + slide[1] * normal[1] + slide[2] * normal[2]
        var squared = 0.0
        for (axis in 0 until 3) {
            slide[axis] -= along * normal[axis]
            squared += slide[axis] * slide[axis]
        }
        val keep = if (squared > most * most) most / sqrt(squared) else 1.0
        for (axis in 0 until 3) held[at + axis] = keep * slide[axis]
    }

    /** How deep the pair whose separation is in [normal] is in contact, m. Set by [pairLoad]. */
    private var depth = 0.0

    /**
     * How hard the pair just worked out by [pushing] pushes, N: zero when it is out of reach. When it pushes,
     * [normal] is made a unit and [depth] is set.
     */
    private fun pairLoad(): Double {
        val betweenCloth = ids.all { it < mesh.clothVertexCount }
        val radius = if (betweenCloth) physics.clothContactRadius else physics.bodyContactRadius
        val distance = sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
        depth = radius - distance
        // Primitives that touch have no direction to push along, and the reference leaves them alone too.
        if (distance <= TOUCHING || depth <= 0.0) return 0.0
        val load = (if (betweenCloth) physics.clothContactStiffness else pairContactStiffness) * (depth / radius) * depth
        if (load > 0.0) for (axis in 0 until 3) normal[axis] /= distance
        return load
    }

    private fun vertexTerms(x: DoubleArray, step: StepFrame, gradient: DoubleArray?, parts: DoubleArray) {
        val inverse = 1.0 / (physics.dt * physics.dt)
        val epsilon = physics.frictionSpeed * physics.dt
        val inertial = step.inertial
        val current = step.current
        val planes = step.planes
        for (v in 0 until model.vertexCount) {
            val i = 3 * v
            val m = model.mass[v]
            val dx = x[i] - inertial[i]
            val dy = x[i + 1] - inertial[i + 1]
            val dz = x[i + 2] - inertial[i + 2]
            parts[Term.INERTIA] += 0.5 * m * (dx * dx + dy * dy + dz * dz) * inverse
            parts[Term.GRAVITY] += physics.gravity * m * x[i + 1]
            if (gradient != null) {
                gradient[i] += m * dx * inverse
                gradient[i + 1] += m * dy * inverse + physics.gravity * m
                gradient[i + 2] += m * dz * inverse
            }
            if (planes == null || physics.bodyContactStiffness == 0.0) continue
            for (part in 0 until planes.parts) {
                val p = 3 * (v * planes.parts + part)
                val nx = planes.normals[p]
                val ny = planes.normals[p + 1]
                val nz = planes.normals[p + 2]
                val gap = (x[i] - planes.points[p]) * nx + (x[i + 1] - planes.points[p + 1]) * ny + (x[i + 2] - planes.points[p + 2]) * nz
                val penetration = max(physics.bodyContactRadius - gap, 0.0)
                val load = physics.bodyContactStiffness * (penetration / physics.bodyContactRadius) * penetration
                val plane = v * planes.parts + part
                val spring = if (frictionLag == Lag.REPLAY) lag.plane(plane) else 0.0
                if (frictionLag == Lag.RECORD) lag.setPlane(plane, 0.0)
                if (load <= 0.0 && spring <= 0.0) continue
                parts[Term.BODY_CONTACT] += load * penetration / 3.0
                slide[0] = planes.held[p] + x[i] - current[i] - planes.displacement[p]
                slide[1] = planes.held[p + 1] + x[i + 1] - current[i + 1] - planes.displacement[p + 1]
                slide[2] = planes.held[p + 2] + x[i + 2] - current[i + 2] - planes.displacement[p + 2]
                normal[0] = nx
                normal[1] = ny
                normal[2] = nz
                parts[Term.BODY_FRICTION] += rubbing(physics.bodyFriction * load, epsilon, spring)
                if (frictionLag == Lag.RECORD) lag.setPlane(plane, friction.secant(physics.bodyFriction * load, epsilon))
                if (gradient != null) {
                    gradient[i] += slip[0] - load * nx
                    gradient[i + 1] += slip[1] - load * ny
                    gradient[i + 2] += slip[2] - load * nz
                }
            }
        }
    }

    private fun stretching(x: DoubleArray, gradient: DoubleArray?, parts: DoubleArray) {
        val faces = model.topology.faces
        for (f in 0 until model.topology.faceCount) {
            val i = 3 * faces[3 * f]
            val j = 3 * faces[3 * f + 1]
            val k = 3 * faces[3 * f + 2]
            val ax = x[j] - x[i]
            val ay = x[j + 1] - x[i + 1]
            val az = x[j + 2] - x[i + 2]
            val bx = x[k] - x[i]
            val by = x[k + 1] - x[i + 1]
            val bz = x[k + 2] - x[i + 2]
            val d00 = model.restInverse[4 * f]
            val d01 = model.restInverse[4 * f + 1]
            val d10 = model.restInverse[4 * f + 2]
            val d11 = model.restInverse[4 * f + 3]
            // The two columns of the deformation gradient.
            val f0x = ax * d00 + bx * d10
            val f0y = ay * d00 + by * d10
            val f0z = az * d00 + bz * d10
            val f1x = ax * d01 + bx * d11
            val f1y = ay * d01 + by * d11
            val f1z = az * d01 + bz * d11
            val cx = f0y * f1z - f0z * f1y
            val cy = f0z * f1x - f0x * f1z
            val cz = f0x * f1y - f0y * f1x
            val determinant = cx * cx + cy * cy + cz * cz
            // The area ratio is held above 1e-10, and the energy continues as a straight line in the determinant below.
            val ratio = sqrt(max(determinant, COLLAPSED))
            val mu = model.faceShear[f]
            val bulk = model.faceBulk[f]
            val slope = (bulk * (1e-10 - 1.0) - mu) / 2e-10
            val area = model.faceArea[f]
            var density = 0.5 * mu * (f0x * f0x + f0y * f0y + f0z * f0z + f1x * f1x + f1y * f1y + f1z * f1z - 2.0 * ratio) +
                0.5 * bulk * (ratio - 1.0) * (ratio - 1.0)
            if (determinant < COLLAPSED) density += slope * (determinant - COLLAPSED)
            parts[Term.STRETCHING] += area * density
            if (gradient == null) continue
            val derivative = if (determinant < COLLAPSED) slope else (bulk * (ratio - 1.0) - mu) / (2.0 * ratio)
            // cross(f1, c) and cross(c, f0)
            val p0x = area * (mu * f0x + 2.0 * derivative * (f1y * cz - f1z * cy))
            val p0y = area * (mu * f0y + 2.0 * derivative * (f1z * cx - f1x * cz))
            val p0z = area * (mu * f0z + 2.0 * derivative * (f1x * cy - f1y * cx))
            val p1x = area * (mu * f1x + 2.0 * derivative * (cy * f0z - cz * f0y))
            val p1y = area * (mu * f1y + 2.0 * derivative * (cz * f0x - cx * f0z))
            val p1z = area * (mu * f1z + 2.0 * derivative * (cx * f0y - cy * f0x))
            val g1x = p0x * d00 + p1x * d01
            val g1y = p0y * d00 + p1y * d01
            val g1z = p0z * d00 + p1z * d01
            val g2x = p0x * d10 + p1x * d11
            val g2y = p0y * d10 + p1y * d11
            val g2z = p0z * d10 + p1z * d11
            gradient[i] -= g1x + g2x
            gradient[i + 1] -= g1y + g2y
            gradient[i + 2] -= g1z + g2z
            gradient[j] += g1x
            gradient[j + 1] += g1y
            gradient[j + 2] += g1z
            gradient[k] += g2x
            gradient[k + 1] += g2y
            gradient[k + 2] += g2z
        }
    }

    private fun bending(x: DoubleArray, gradient: DoubleArray?, parts: DoubleArray) {
        val hinges = model.topology.hinges
        for (h in 0 until model.topology.hingeCount) {
            val i0 = 3 * hinges[4 * h]
            val i1 = 3 * hinges[4 * h + 1]
            val i2 = 3 * hinges[4 * h + 2]
            val i3 = 3 * hinges[4 * h + 3]
            val ax = x[i2] - x[i0]
            val ay = x[i2 + 1] - x[i0 + 1]
            val az = x[i2 + 2] - x[i0 + 2]
            val bx = x[i3] - x[i0]
            val by = x[i3 + 1] - x[i0 + 1]
            val bz = x[i3 + 2] - x[i0 + 2]
            val cx = x[i3] - x[i1]
            val cy = x[i3 + 1] - x[i1 + 1]
            val cz = x[i3 + 2] - x[i1 + 2]
            val dx = x[i2] - x[i1]
            val dy = x[i2 + 1] - x[i1 + 1]
            val dz = x[i2 + 2] - x[i1 + 2]
            val ex = x[i3] - x[i2]
            val ey = x[i3 + 1] - x[i2 + 1]
            val ez = x[i3 + 2] - x[i2 + 2]
            // The normals of the two triangles, not yet of unit length.
            var n1x = ay * bz - az * by
            var n1y = az * bx - ax * bz
            var n1z = ax * by - ay * bx
            var n2x = cy * dz - cz * dy
            var n2y = cz * dx - cx * dz
            var n2z = cx * dy - cy * dx
            val al = sqrt(n1x * n1x + n1y * n1y + n1z * n1z)
            val bl = sqrt(n2x * n2x + n2y * n2y + n2z * n2z)
            val el = sqrt(ex * ex + ey * ey + ez * ez)
            if (al < DEGENERATE || bl < DEGENERATE || el < DEGENERATE) continue
            n1x /= al
            n1y /= al
            n1z /= al
            n2x /= bl
            n2y /= bl
            n2z /= bl
            val tx = ex / el
            val ty = ey / el
            val tz = ez / el
            val crx = n1y * n2z - n1z * n2y
            val cry = n1z * n2x - n1x * n2z
            val crz = n1x * n2y - n1y * n2x
            val cosine = n1x * n2x + n1y * n2y + n1z * n2z
            val sine = tx * crx + ty * cry + tz * crz
            val angle = atan2(sine, cosine) - model.hingeRestAngle[h]
            val weight = model.hingeWeight[h]
            parts[Term.BENDING] += 0.5 * weight * angle * angle
            if (gradient == null) continue
            val scale = weight * angle / (cosine * cosine + sine * sine)
            val dc = -sine * scale
            val ds = cosine * scale
            // Derivatives by each unit vector, with the part along it removed and divided by its length.
            var ux = dc * n2x + ds * (n2y * tz - n2z * ty)
            var uy = dc * n2y + ds * (n2z * tx - n2x * tz)
            var uz = dc * n2z + ds * (n2x * ty - n2y * tx)
            var along = n1x * ux + n1y * uy + n1z * uz
            val g1x = (ux - n1x * along) / al
            val g1y = (uy - n1y * along) / al
            val g1z = (uz - n1z * along) / al
            ux = dc * n1x + ds * (ty * n1z - tz * n1y)
            uy = dc * n1y + ds * (tz * n1x - tx * n1z)
            uz = dc * n1z + ds * (tx * n1y - ty * n1x)
            along = n2x * ux + n2y * uy + n2z * uz
            val g2x = (ux - n2x * along) / bl
            val g2y = (uy - n2y * along) / bl
            val g2z = (uz - n2z * along) / bl
            ux = ds * crx
            uy = ds * cry
            uz = ds * crz
            along = tx * ux + ty * uy + tz * uz
            val gex = (ux - tx * along) / el
            val gey = (uy - ty * along) / el
            val gez = (uz - tz * along) / el
            // ga = b x g1, gb = g1 x a, gc = d x g2, gd = g2 x c
            val gax = by * g1z - bz * g1y
            val gay = bz * g1x - bx * g1z
            val gaz = bx * g1y - by * g1x
            val gbx = g1y * az - g1z * ay
            val gby = g1z * ax - g1x * az
            val gbz = g1x * ay - g1y * ax
            val gcx = dy * g2z - dz * g2y
            val gcy = dz * g2x - dx * g2z
            val gcz = dx * g2y - dy * g2x
            val gdx = g2y * cz - g2z * cy
            val gdy = g2z * cx - g2x * cz
            val gdz = g2x * cy - g2y * cx
            gradient[i0] -= gax + gbx
            gradient[i0 + 1] -= gay + gby
            gradient[i0 + 2] -= gaz + gbz
            gradient[i1] -= gcx + gdx
            gradient[i1 + 1] -= gcy + gdy
            gradient[i1 + 2] -= gcz + gdz
            gradient[i2] += gax + gdx - gex
            gradient[i2 + 1] += gay + gdy - gey
            gradient[i2 + 2] += gaz + gdz - gez
            gradient[i3] += gbx + gcx + gex
            gradient[i3 + 1] += gby + gcy + gey
            gradient[i3 + 2] += gbz + gcz + gez
        }
    }

    private val ids = IntArray(4)
    private val weights = DoubleArray(4)

    private fun pairContact(x: DoubleArray, current: DoubleArray, pairs: ContactPairs, gradient: DoubleArray?, parts: DoubleArray) {
        val epsilon = physics.frictionSpeed * physics.dt
        for (p in 0 until pairs.vertexFaceCount + pairs.edgeEdgeCount) {
            if (!pushing(x, pairs, p)) continue
            val coefficient = if (ids.all { it < mesh.clothVertexCount }) physics.clothFriction else physics.bodyFriction
            val load = pairLoad()
            if (load > 0.0) {
                parts[Term.CLOTH_CONTACT] += load * depth / 3.0
                if (gradient != null) push(gradient, load)
            }
            val spring = if (frictionLag == Lag.REPLAY) lag.restore(p, normal, weights) else 0.0
            if (frictionLag == Lag.RECORD) lag.store(p, 0.0, normal, weights)
            if (load <= 0.0 && spring <= 0.0) continue
            slideOf(x, current, pairs.held, 3 * p)
            parts[Term.CLOTH_FRICTION] += rubbing(coefficient * load, epsilon, spring)
            if (frictionLag == Lag.RECORD) lag.store(p, friction.secant(coefficient * load, epsilon), normal, weights)
            if (gradient != null) rub(gradient)
        }
    }

    /** Friction's energy for the slide and direction now set, under [grip]: on replay, that of the recorded [spring]. */
    private fun rubbing(grip: Double, epsilon: Double, spring: Double): Double =
        if (frictionLag == Lag.REPLAY) friction.spring(spring) else friction.work(grip, epsilon)

    /** How far the contact point of the pair in [ids] has slid: what it had [held] from [at], and its way since the step began. */
    private fun slideOf(x: DoubleArray, current: DoubleArray, held: DoubleArray, at: Int) {
        // A list of pairs made by hand, as tests make them, holds nothing.
        for (axis in 0 until 3) slide[axis] = if (at + axis < held.size) held[at + axis] else 0.0
        for (corner in 0 until 4) {
            val i = 3 * ids[corner]
            for (axis in 0 until 3) slide[axis] += weights[corner] * (x[i + axis] - current[i + axis])
        }
    }

    /** Shares the contact force of the pair in [ids], pushing along [normal] under [load], among its vertices. */
    private fun push(gradient: DoubleArray, load: Double) {
        for (corner in 0 until 4) {
            val i = 3 * ids[corner]
            for (axis in 0 until 3) gradient[i + axis] -= weights[corner] * load * normal[axis]
        }
    }

    /** Shares the friction just worked out for the pair in [ids] among its vertices. */
    private fun rub(gradient: DoubleArray) {
        for (corner in 0 until 4) {
            val i = 3 * ids[corner]
            for (axis in 0 until 3) gradient[i + axis] += weights[corner] * slip[axis]
        }
    }

    /** Whether pair [p] pushes at all. When it does, its vertices, weights and separation are worked out. */
    private fun pushing(x: DoubleArray, pairs: ContactPairs, p: Int): Boolean {
        val row = p - pairs.vertexFaceCount
        val pushes = if (row < 0) pairs.vertexFacePushes[p] else pairs.edgeEdgePushes[row]
        if (pushes && row < 0) vertexFace(x, pairs.vertex[p], pairs.face[p])
        if (pushes && row >= 0) edgeEdge(x, pairs.firstEdge[row], pairs.secondEdge[row])
        return pushes
    }

    /** The pair's four vertices into [ids], their weights into [weights], and the separation, not yet a unit, into [normal]. */
    private fun vertexFace(x: DoubleArray, vertex: Int, face: Int) {
        ids[0] = vertex
        ids[1] = mesh.faces[3 * face]
        ids[2] = mesh.faces[3 * face + 1]
        ids[3] = mesh.faces[3 * face + 2]
        closest.from(x, 3 * vertex).onTriangle(x, 3 * ids[1], 3 * ids[2], 3 * ids[3])
        for (axis in 0 until 3) normal[axis] = x[3 * vertex + axis] - closest.out[axis]
        weights[0] = 1.0
        weights[1] = -closest.out[3]
        weights[2] = -closest.out[4]
        weights[3] = -closest.out[5]
    }

    private fun edgeEdge(x: DoubleArray, first: Int, second: Int) {
        ids[0] = mesh.edges[2 * first]
        ids[1] = mesh.edges[2 * first + 1]
        ids[2] = mesh.edges[2 * second]
        ids[3] = mesh.edges[2 * second + 1]
        val a = 3 * ids[0]
        val b = 3 * ids[1]
        val c = 3 * ids[2]
        val d = 3 * ids[3]
        closest.betweenEdges(x, a, b, c, d)
        val s = closest.s
        val t = closest.t
        for (axis in 0 until 3) {
            normal[axis] = x[a + axis] + s * (x[b + axis] - x[a + axis]) - x[c + axis] - t * (x[d + axis] - x[c + axis])
        }
        weights[0] = 1.0 - s
        weights[1] = s
        weights[2] = t - 1.0
        weights[3] = -t
    }

    private fun stitching(x: DoubleArray, gradient: DoubleArray?, parts: DoubleArray) {
        val stitches = model.stitches
        val k = stitches.stiffness
        for (row in 0 until stitches.count) {
            val i = 3 * stitches.indices[3 * row]
            val j = 3 * stitches.indices[3 * row + 1]
            val l = 3 * stitches.indices[3 * row + 2]
            val r = stitches.ratio[row]
            val gx = x[i] - x[j] - r * (x[l] - x[j])
            val gy = x[i + 1] - x[j + 1] - r * (x[l + 1] - x[j + 1])
            val gz = x[i + 2] - x[j + 2] - r * (x[l + 2] - x[j + 2])
            val length = sqrt(gx * gx + gy * gy + gz * gz)
            val over = length - stitches.rest[row]
            if (over <= 0.0) continue
            // Past the limit the pull stays what it is there, and the energy goes on in a straight line.
            val taut = stitches.limit / k
            parts[Term.STITCH] += if (over <= taut) 0.5 * k * over * over else stitches.limit * (over - 0.5 * taut)
            if (gradient == null) continue
            val pull = min(k * over, stitches.limit) / length
            gradient[i] += pull * gx
            gradient[i + 1] += pull * gy
            gradient[i + 2] += pull * gz
            gradient[j] -= (1.0 - r) * pull * gx
            gradient[j + 1] -= (1.0 - r) * pull * gy
            gradient[j + 2] -= (1.0 - r) * pull * gz
            gradient[l] -= r * pull * gx
            gradient[l + 1] -= r * pull * gy
            gradient[l + 2] -= r * pull * gz
        }
    }

    /** The parts of the energy, as indices into the `terms` of [evaluate]. */
    public object Term {
        public const val INERTIA: Int = 0
        public const val STRETCHING: Int = 1
        public const val BENDING: Int = 2
        public const val GRAVITY: Int = 3
        public const val BODY_CONTACT: Int = 4
        public const val BODY_FRICTION: Int = 5
        public const val CLOTH_CONTACT: Int = 6
        public const val CLOTH_FRICTION: Int = 7
        public const val STITCH: Int = 8
        public const val COUNT: Int = 9
    }

    private companion object {
        /** The squared area ratio below which a triangle counts as collapsed. */
        const val COLLAPSED = 1e-20

        /** The distance below which two primitives count as touching, m, as in the reference. */
        const val TOUCHING = 1e-9

        /** The length below which a hinge has no defined angle, as in the reference. */
        const val DEGENERATE = 1e-6
    }
}

/**
 * Smoothed Coulomb friction, as `friction_work` of the NeDO reference: below the sliding distance `epsilon` the force
 * rises smoothly from zero, and beyond it the force is the load, against the movement.
 */
internal class Friction {
    /** In: how far the contact point has slid during the step. */
    val slide = DoubleArray(3)

    /** In: the unit direction of the contact. Sliding along it does not count. */
    val normal = DoubleArray(3)

    /** Out: the derivative of the work by [slide]. */
    val gradient = DoubleArray(3)

    /** The work friction has done under [load], a friction coefficient times a contact force. */
    fun work(load: Double, epsilon: Double): Double {
        val along = slide[0] * normal[0] + slide[1] * normal[1] + slide[2] * normal[2]
        val tx = slide[0] - along * normal[0]
        val ty = slide[1] - along * normal[1]
        val tz = slide[2] - along * normal[2]
        val distance = sqrt(tx * tx + ty * ty + tz * tz)
        val ratio = min(distance / epsilon, 1.0)
        val sliding = distance >= epsilon
        val derivative = if (sliding) load else load * ratio * (2.0 - ratio)
        gradient.fill(0.0)
        if (distance > 0.0) {
            gradient[0] = derivative * tx / distance
            gradient[1] = derivative * ty / distance
            gradient[2] = derivative * tz / distance
        }
        return if (sliding) load * (distance - epsilon / 3.0) else load * distance * ratio * (1.0 - ratio / 3.0)
    }

    /**
     * The stiffness of the spring that pulls as hard as friction under [load] does at [slide]: its force over the
     * slide. [gradient] is left as it is.
     */
    fun secant(load: Double, epsilon: Double): Double {
        val along = slide[0] * normal[0] + slide[1] * normal[1] + slide[2] * normal[2]
        val distance = sqrt(max(slide[0] * slide[0] + slide[1] * slide[1] + slide[2] * slide[2] - along * along, 0.0))
        return if (distance >= epsilon) load / distance else load * (2.0 - distance / epsilon) / epsilon
    }

    /** The energy of a spring of [stiffness] stretched along the contact by [slide], with its derivative in [gradient]. */
    fun spring(stiffness: Double): Double {
        val along = slide[0] * normal[0] + slide[1] * normal[1] + slide[2] * normal[2]
        var squared = 0.0
        for (axis in 0 until 3) {
            val across = slide[axis] - along * normal[axis]
            gradient[axis] = stiffness * across
            squared += across * across
        }
        return 0.5 * stiffness * squared
    }
}

/** Whether friction is taken as it is, taken as it is and recorded, or replayed from what was last recorded. */
internal enum class Lag { NONE, RECORD, REPLAY }

/** For every contact, the spring that stands in for its friction on [Lag.REPLAY], as last recorded. */
internal class FrictionLag {
    private var planes = DoubleArray(0)
    private var pairs = DoubleArray(0)

    /** The stiffness of the spring of body plane [index]. */
    fun plane(index: Int): Double = if (index < planes.size) planes[index] else 0.0

    fun setPlane(index: Int, stiffness: Double) {
        if (index >= planes.size) planes = planes.copyOf(maxOf(2 * planes.size, index + 1))
        planes[index] = stiffness
    }

    /** Keeps the spring of pair [index]: its [stiffness], the contact's direction and how its vertices share it. */
    fun store(index: Int, stiffness: Double, normal: DoubleArray, weights: DoubleArray) {
        val at = WIDTH * index
        if (at + WIDTH > pairs.size) pairs = pairs.copyOf(maxOf(2 * pairs.size, at + WIDTH))
        pairs[at] = stiffness
        normal.copyInto(pairs, at + 1)
        weights.copyInto(pairs, at + 4)
    }

    /** The stiffness of the spring of pair [index]. When it has one, [normal] and [weights] are set to what was kept. */
    fun restore(index: Int, normal: DoubleArray, weights: DoubleArray): Double {
        val at = WIDTH * index
        if (at + WIDTH > pairs.size || pairs[at] <= 0.0) return 0.0
        pairs.copyInto(normal, 0, at + 1, at + 4)
        pairs.copyInto(weights, 0, at + 4, at + WIDTH)
        return pairs[at]
    }

    private companion object {
        /** Numbers kept per pair: the stiffness, three of the direction and four weights. */
        const val WIDTH = 8
    }
}
