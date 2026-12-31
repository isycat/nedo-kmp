package com.isycat.nedo.sim

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class EnergyTest {
    private val sheet = Sheet(columns = 4, rows = 4, size = 0.05)

    /** A scene in which every term of the energy is at work, with wide contact so that many pairs touch. */
    private class Scene(val energy: ClothEnergy, val x: DoubleArray, val frame: StepFrame)

    private fun scene(seed: Int, friction: Double = 0.0): Scene {
        val random = Random(seed)
        val physics = Physics(bodyContactRadius = 0.04, clothContactRadius = 0.06, bodyFriction = friction, clothFriction = friction)
        // The second stitch is slack below a rest length and taut here; the first is stretched past the limit of its pull.
        val stitches =
            Stitches(
                intArrayOf(0, 24, 23, 4, 20, 21),
                doubleArrayOf(0.0, 0.3),
                stiffness = 50.0,
                rest = doubleArrayOf(0.0, 0.05),
                limit = 1.5,
            )
        val model = ClothModel.ofRestMesh(sheet.positions, sheet.faces, ClothMaterial(), stitches = stitches)
        for (h in 0 until model.topology.hingeCount) model.hingeRestAngle[h] = 0.4 * random.nextDouble() - 0.2
        val mesh = CollisionMesh.of(model.topology)
        val x = jittered(sheet.positions, 0.02, random)
        val current = jittered(x, 0.004, random)
        val planes = BodyPlanes(model.vertexCount, parts = 2)
        for (v in 0 until model.vertexCount) {
            for (part in 0 until 2) {
                val p = 3 * (2 * v + part)
                val n = doubleArrayOf(random.nextDouble() - 0.5, 1.0, random.nextDouble() - 0.5)
                val length = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
                for (axis in 0 until 3) {
                    planes.normals[p + axis] = n[axis] / length
                    planes.points[p + axis] = x[3 * v + axis] - 0.03 * random.nextDouble() * n[axis] / length
                    planes.displacement[p + axis] = 0.002 * (random.nextDouble() - 0.5)
                }
            }
        }
        val pairs = ContactPairs()
        for (v in 0 until model.vertexCount) {
            for (f in 0 until model.topology.faceCount) {
                if ((0 until 3).none { model.topology.faces[3 * f + it] == v }) pairs.addVertexFace(v, f)
            }
        }
        for (a in 0 until model.topology.edgeCount) {
            for (b in a + 1 until model.topology.edgeCount) {
                val ends = setOf(
                    model.topology.edges[2 * a],
                    model.topology.edges[2 * a + 1],
                    model.topology.edges[2 * b],
                    model.topology.edges[2 * b + 1],
                )
                if (ends.size == 4) pairs.addEdgeEdge(a, b)
            }
        }
        return Scene(ClothEnergy(model, physics, mesh), x, StepFrame(jittered(x, 0.003, random), current, planes, pairs))
    }

    @Test
    fun theGradientOfEveryTermMatchesDifferencesOfItsValue() {
        val scene = scene(seed = 7)
        val terms = DoubleArray(ClothEnergy.Term.COUNT)
        scene(seed = 7, friction = 0.6).let { it.energy.evaluate(it.x, it.frame, null, terms) }
        for (term in 0 until ClothEnergy.Term.COUNT) assertTrue(terms[term] != 0.0, "term $term is not at work in this scene")
        // Friction is left out here: its gradient takes the contact load as given, so it is checked by itself below.
        assertGradientMatches(scene, "all terms but friction")
    }

    @Test
    fun frictionPullsAgainstSlidingWithAForceUpToTheLoad() {
        val friction = Friction()
        val random = Random(11)
        val epsilon = 1e-4
        val load = 3.0
        doubleArrayOf(0.6, 0.8, 0.0).copyInto(friction.normal)
        for (scale in doubleArrayOf(1e-6, 5e-5, 1e-4, 1e-3)) {
            val slide = DoubleArray(3) { scale * (2.0 * random.nextDouble() - 1.0) }
            slide.copyInto(friction.slide)
            friction.work(load, epsilon)
            val gradient = friction.gradient.copyOf()
            val along = slide[0] * 0.6 + slide[1] * 0.8
            val tangent = DoubleArray(3) { slide[it] - along * friction.normal[it] }
            val distance = sqrt(tangent.sumOf { it * it })
            val size = sqrt(gradient.sumOf { it * it })
            assertEquals(0.0, gradient[0] * 0.6 + gradient[1] * 0.8, 1e-12, "friction acts across the contact direction")
            assertTrue(size <= load * (1 + 1e-12), "friction never exceeds the load")
            if (distance >= epsilon) assertEquals(load, size, 1e-12)
            for (axis in 0 until 3) {
                val step = 1e-9
                friction.slide[axis] = slide[axis] + step
                val above = friction.work(load, epsilon)
                friction.slide[axis] = slide[axis] - step
                val below = friction.work(load, epsilon)
                friction.slide[axis] = slide[axis]
                assertEquals((above - below) / (2 * step), gradient[axis], 1e-5 * load)
            }
        }
    }

    @Test
    fun theGradientMatchesWithoutContact() {
        val scene = scene(seed = 3)
        scene.frame.planes = null
        scene.frame.pairs = null
        assertGradientMatches(scene, "inertia, gravity, membrane, bending and stitches")
    }

    @Test
    fun theGradientMatchesWithTheBodyAlone() {
        val scene = scene(seed = 4)
        scene.frame.pairs = null
        assertGradientMatches(scene, "with body planes")
    }

    @Test
    fun theGradientMatchesWithClothContactAlone() {
        val scene = scene(seed = 5)
        scene.frame.planes = null
        assertGradientMatches(scene, "with cloth contact")
    }

    private fun assertGradientMatches(scene: Scene, what: String) {
        val gradient = DoubleArray(scene.x.size)
        scene.energy.evaluate(scene.x, scene.frame, gradient)
        val step = 1e-6
        var worst = 0.0
        var largest = 0.0
        for (i in scene.x.indices) {
            val kept = scene.x[i]
            scene.x[i] = kept + step
            val above = scene.energy.evaluate(scene.x, scene.frame)
            scene.x[i] = kept - step
            val below = scene.energy.evaluate(scene.x, scene.frame)
            scene.x[i] = kept
            worst = max(worst, abs((above - below) / (2 * step) - gradient[i]))
            largest = max(largest, abs(gradient[i]))
        }
        assertTrue(worst < 1e-6 * largest, "$what: the gradient is off by $worst where its largest entry is $largest")
    }

    @Test
    fun aRestingSheetHasNoElasticEnergyAndNoElasticForce() {
        val model = ClothModel.ofRestMesh(sheet.positions, sheet.faces)
        val energy = ClothEnergy(model, Physics(gravity = 0.0), CollisionMesh.of(model.topology))
        val gradient = DoubleArray(sheet.positions.size)
        val terms = DoubleArray(ClothEnergy.Term.COUNT)
        energy.evaluate(sheet.positions, StepFrame(sheet.positions, sheet.positions), gradient, terms)
        assertEquals(0.0, terms.sum(), 1e-15)
        assertTrue(gradient.all { abs(it) < 1e-12 })
    }

    @Test
    fun theVertexMassesAddUpToAreaTimesDensity() {
        val model = ClothModel.ofRestMesh(sheet.positions, sheet.faces, ClothMaterial(density = 0.25))
        assertEquals(0.25 * 0.2 * 0.2, model.mass.sum(), 1e-12)
    }

    @Test
    fun aStretchedSheetStoresTheEnergyOfTheMembraneModel() {
        // Stretch by 10% along x: F = diag(1.1, 1). Neo-Hookean density: mu/2 (|F|² - 2 - 2 (J - 1)) + bulk/2 (J - 1)².
        val material = ClothMaterial(shear = 10.0, area = 20.0)
        val model = ClothModel.ofRestMesh(sheet.positions, sheet.faces, material)
        val energy = ClothEnergy(model, Physics(gravity = 0.0), CollisionMesh.of(model.topology))
        val x = DoubleArray(sheet.positions.size) { if (it % 3 == 0) 1.1 * sheet.positions[it] else sheet.positions[it] }
        val terms = DoubleArray(ClothEnergy.Term.COUNT)
        energy.evaluate(x, StepFrame(x, x), null, terms)
        val density = 0.5 * 10.0 * (1.21 + 1.0 - 2.0 * 1.1) + 0.5 * 30.0 * 0.01
        assertEquals(density * 0.04, terms[ClothEnergy.Term.STRETCHING], 1e-12)
    }
}
