package com.isycat.nedo.sim

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * The classical optimizer: Newton's method, with each linear system solved by conjugate gradients and never formed.
 * The product of the Hessian with a direction is taken from two gradients a micrometre apart, so this optimizer needs
 * nothing from the energy but its gradient, and stays correct when an energy term changes.
 *
 * It couples the whole cloth in one proposal, which a per-vertex method cannot, and it converges to the solved step
 * that the learned optimizer only approaches. It is the reference the learned optimizer is measured against, the
 * fallback when a solve stalls, and what brings cloth fully to rest.
 *
 * One proposal costs up to `2 * linearSteps + 13` gradient evaluations.
 *
 * @property linearSteps the most conjugate gradient steps spent on one proposal.
 */
public class NewtonOptimizer(private val linearSteps: Int = 60) : Optimizer {
    private var direction = DoubleArray(0)
    private var residual = DoubleArray(0)
    private var conditioned = DoubleArray(0)
    private var search = DoubleArray(0)
    private var curved = DoubleArray(0)
    private var probe = DoubleArray(0)
    private var above = DoubleArray(0)
    private var below = DoubleArray(0)
    private var inverse = DoubleArray(0)
    private var reach = Double.POSITIVE_INFINITY

    /** How many conjugate gradient steps the last proposal took, and the share of its Newton step the line search kept. */
    public var lastLinearSteps: Int = 0
        private set
    public var lastStepShare: Double = 0.0
        private set

    override fun propose(problem: StepProblem, x: DoubleArray, gradient: DoubleArray, update: DoubleArray) {
        val model = problem.model
        val size = 3 * model.vertexCount
        if (direction.size != size) allocate(size)
        for (i in 0 until size) {
            val free = !model.pinned[i / 3]
            // Each vertex's own stiffness conditions the system: a stitched or pressed vertex is held a thousand
            // times harder than a free one, and without this the solve spends its steps on that difference.
            inverse[i] = if (free) problem.stiffnessInverse(i / 3) else 0.0
            residual[i] = if (free) -gradient[i] else 0.0
            direction[i] = 0.0
            conditioned[i] = inverse[i] * residual[i]
            search[i] = conditioned[i]
        }
        val start = sqrt(dot(residual, residual, size))
        update.fill(0.0, 0, size)
        lastLinearSteps = 0
        lastStepShare = 0.0
        if (start == 0.0) return
        // Solved more exactly as the answer nears, which gives Newton's fast final convergence without wasted work early.
        val enough = start * min(LOOSEST, sqrt(start / max(largest(x, size), 1.0)))
        solve(problem, x, size, enough)
        if (lastLinearSteps == 0) for (i in 0 until size) direction[i] = inverse[i] * -gradient[i]
        lastStepShare = lineSearch(problem, x, gradient, size)
        for (i in 0 until size) update[i] = lastStepShare * direction[i]
    }

    /** Conjugate gradients on the Newton system, until its residual is below [enough] or the steps run out. */
    private fun solve(problem: StepProblem, x: DoubleArray, size: Int, enough: Double) {
        var energyAlong = dot(residual, conditioned, size)
        while (lastLinearSteps < linearSteps) {
            curvature(problem, x, size)
            val bend = dot(search, curved, size)
            // A direction the energy curves down along has no minimum to step to, which is how cloth under
            // compression buckles. Going along it as far as one move may reach lowers the energy most (Steihaug).
            if (bend <= 0.0) {
                if (reach < Double.POSITIVE_INFINITY) toReach(size)
                break
            }
            val step = energyAlong / bend
            for (i in 0 until size) {
                direction[i] += step * search[i]
                residual[i] -= step * curved[i]
                conditioned[i] = inverse[i] * residual[i]
            }
            lastLinearSteps++
            if (sqrt(dot(residual, residual, size)) < enough) break
            val next = dot(residual, conditioned, size)
            for (i in 0 until size) search[i] = conditioned[i] + next / energyAlong * search[i]
            energyAlong = next
        }
    }

    override fun taken(move: DoubleArray, longest: Double) {
        // Newton's method carries nothing from one proposal to the next but how far a vertex may go at once.
        reach = longest
    }

    /** Adds as much of [search] to [direction] as takes the first vertex to the furthest it may move at once. */
    private fun toReach(size: Int) {
        var share = Double.POSITIVE_INFINITY
        for (v in 0 until size / 3) {
            val i = 3 * v
            val a = search[i] * search[i] + search[i + 1] * search[i + 1] + search[i + 2] * search[i + 2]
            if (a == 0.0) continue
            val b = direction[i] * search[i] + direction[i + 1] * search[i + 1] + direction[i + 2] * search[i + 2]
            val c = direction[i] * direction[i] + direction[i + 1] * direction[i + 1] + direction[i + 2] * direction[i + 2] - reach * reach
            // The positive root of |direction + share * search| = reach; a vertex already past it gets none.
            share = min(share, max(0.0, (-b + sqrt(max(b * b - a * c, 0.0))) / a))
        }
        if (share < Double.POSITIVE_INFINITY) {
            for (i in 0 until size) direction[i] += share * search[i]
            lastLinearSteps++
        }
    }

    private fun allocate(size: Int) {
        direction = DoubleArray(size)
        residual = DoubleArray(size)
        conditioned = DoubleArray(size)
        search = DoubleArray(size)
        curved = DoubleArray(size)
        probe = DoubleArray(size)
        above = DoubleArray(size)
        below = DoubleArray(size)
        inverse = DoubleArray(size)
    }

    /** The Hessian times [search] into [curved], from the gradients a small step either side of [x]. */
    private fun curvature(problem: StepProblem, x: DoubleArray, size: Int) {
        val reach = PROBE / max(largest(search, size), Double.MIN_VALUE)
        for (i in 0 until size) probe[i] = x[i] + reach * search[i]
        problem.energy(probe, above)
        for (i in 0 until size) probe[i] = x[i] - reach * search[i]
        problem.energy(probe, below)
        for (i in 0 until size) curved[i] = if (inverse[i] == 0.0) 0.0 else (above[i] - below[i]) / (2.0 * reach)
    }

    /**
     * The share of [direction] that brings the energy nearest its lowest along it. The whole of it is tried first,
     * which is right wherever the energy is as smooth as Newton's method takes it to be. Where it is not, as when
     * cloth lands on the body or starts to slide, the lowest point is closed in on between a share the energy still
     * falls at and one it rises at, by where the slopes at the two say it lies.
     */
    private fun lineSearch(problem: StepProblem, x: DoubleArray, gradient: DoubleArray, size: Int): Double {
        val before = problem.energy(x)
        val slope = dot(gradient, direction, size)
        var low = 0.0
        var lowSlope = slope
        var high = 1.0
        var highSlope = 0.0
        var share = 1.0
        repeat(SEARCHES) {
            for (i in 0 until size) probe[i] = x[i] + share * direction[i]
            val lower = problem.energy(probe, above) <= before + ARMIJO * share * slope
            val along = dot(above, direction, size)
            // Level enough to stop at. The whole direction is also taken while the energy still falls along it.
            val level = along <= -FLAT * slope && (share == 1.0 || along >= FLAT * slope)
            if (lower && level) return share
            if (lower && along < 0.0) {
                low = share
                lowSlope = along
            } else {
                high = share
                // Past a rise in the energy the slope may point either way; counting it as level halves the bracket.
                highSlope = if (lower) along else -lowSlope
            }
            val guess = low + (high - low) * lowSlope / (lowSlope - highSlope)
            share = guess.coerceIn(low + NARROWEST * (high - low), high - NARROWEST * (high - low))
        }
        return if (low > 0.0) low else share
    }

    private fun dot(a: DoubleArray, b: DoubleArray, size: Int): Double {
        var sum = 0.0
        for (i in 0 until size) sum += a[i] * b[i]
        return sum
    }

    private fun largest(a: DoubleArray, size: Int): Double {
        var most = 0.0
        for (i in 0 until size) most = max(most, abs(a[i]))
        return most
    }

    private companion object {
        /** How far apart, m, the two gradients of a Hessian product are taken: the square root of float spacing at 1 m. */
        const val PROBE = 1e-6

        /** The linear system is never solved more loosely than to this share of its right-hand side. */
        const val LOOSEST = 0.1

        /** Armijo's sufficient-decrease share, and the share of the starting slope that counts as level (Wolfe). */
        const val ARMIJO = 1e-4
        const val FLAT = 0.5

        /** How many shares a line search tries, and the least share of its bracket each try cuts away. */
        const val SEARCHES = 12
        const val NARROWEST = 0.1
    }
}
