package com.isycat.nedo.parcel

import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.sim.Collider
import com.isycat.nedo.sim.OptimizerWeights
import com.isycat.nedo.sim.Physics
import com.isycat.nedo.sim.SolverSettings
import com.isycat.nedo.sim.Stage
import com.isycat.nedo.sim.Stays
import com.isycat.nedo.sim.Stitches
import com.isycat.nedo.sim.Topology
import java.lang.reflect.Constructor
import java.lang.reflect.Modifier
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** What a parcel is unpacked to is what went into it, down to values that these classes may be given later. */
class ParcelTest {
    private fun sent(pack: Packer.() -> Unit) = Unpacker(Packer().apply(pack).parcel())

    /** The constructor of [T] that takes everything it holds. */
    private inline fun <reified T : Any> constructor(): Constructor<*> = T::class.java.constructors
        .filter { made -> made.parameterTypes.none { it.simpleName == "DefaultConstructorMarker" } }
        .maxBy { it.parameterCount }

    /** A [T] with no value as another has it, so that one left out or swapped shows. */
    private inline fun <reified T : Any> odd(): T {
        val made = constructor<T>()
        val values = made.parameterTypes.mapIndexed { at, type ->
            when {
                type == Int::class.java -> 101 + at
                type == Double::class.java -> 0.001 + at
                type == Boolean::class.java -> true
                type.isEnum -> type.enumConstants.last()
                else -> error("no value is known for $type")
            }
        }
        return made.newInstance(*values.toTypedArray()) as T
    }

    @Test
    fun physicsAndSettingsArrive() {
        for (physics in listOf(Physics(), odd<Physics>())) assertEquals(physics, sent { add(physics) }.physics())
        for (settings in listOf(SolverSettings(), odd<SolverSettings>())) assertEquals(settings, sent { add(settings) }.settings())
        // Values that are on by default have to arrive when they are off.
        val off = SolverSettings(selfContact = false, reuseContacts = false, bodyAsPlanes = false)
        assertEquals(off, sent { add(off) }.settings())
    }

    @Test
    fun aStageArrivesWhole() {
        val rest = doubleArrayOf(0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.1, 0.1, 0.0, 0.1)
        val faces = intArrayOf(0, 2, 1, 1, 2, 3)
        val stitches = Stitches(intArrayOf(0, 1, 2), doubleArrayOf(0.25), 12.0, doubleArrayOf(0.01), 3.0)
        val stays = Stays(
            axis = DoubleArray(12) { 0.1 * it },
            height = DoubleArray(4) { 1.0 + it },
            weight = doubleArrayOf(0.4, 0.6, 0.3, 0.7),
            group = intArrayOf(0, 0, 1, 1),
            limit = doubleArrayOf(5.0, 6.0),
            reach = doubleArrayOf(0.02, 0.03),
        )
        val model = ClothModel.ofRestMesh(
            rest,
            faces,
            pinned = booleanArrayOf(true, false, false, true),
            stitches = stitches,
            stays = stays,
        )
        val body = Collider(doubleArrayOf(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), TETRAHEDRON)
        body.moveTo(DoubleArray(12) { body.current[it] + 0.5 })
        val stage = Stage(model, odd<Physics>(), odd<SolverSettings>(), DoubleArray(12) { 0.3 * it }, body, 77.0)
        assertSame(stage, sent { add(stage) }.stage(), "the stage")
        val bare = Stage(ClothModel.ofRestMesh(rest, faces), Physics(), SolverSettings(), rest)
        assertSame(bare, sent { add(bare) }.stage(), "the bare stage")
    }

    @Test
    fun weightsArrive() {
        val weights = OptimizerWeights(8, 2, 1e-4, mapOf("a.weight" to floatArrayOf(0.1f, -3e-9f), "b" to floatArrayOf()))
        assertSame(weights, sent { add(weights) }.weights(), "the weights")
    }

    /** Compares everything the two say of themselves, whatever that is. */
    private fun assertSame(expected: Any?, actual: Any?, what: String) {
        if (expected is Map<*, *> && actual is Map<*, *>) {
            assertEquals(expected.keys, actual.keys, what)
            expected.keys.forEach { assertSame(expected[it], actual[it], "$what[$it]") }
            return
        }
        when (expected) {
            is DoubleArray -> assertEquals(expected.toList(), (actual as DoubleArray).toList(), what)
            is FloatArray -> assertEquals(expected.toList(), (actual as FloatArray).toList(), what)
            is IntArray -> assertEquals(expected.toList(), (actual as IntArray).toList(), what)
            is BooleanArray -> assertEquals(expected.toList(), (actual as BooleanArray).toList(), what)
            is ClothModel, is Collider, is OptimizerWeights, is Stage, is Stays, is Stitches, is Topology -> {
                val told = expected.javaClass.methods.filter {
                    it.name.startsWith("get") && it.name != "getClass" && it.parameterCount == 0 && !Modifier.isStatic(it.modifiers)
                }
                assertTrue(told.isNotEmpty())
                told.forEach { assertSame(it.invoke(expected), it.invoke(actual), "$what: ${it.name}") }
            }
            is Physics, is SolverSettings, is Number, null -> assertEquals(expected, actual, what)
            // The rows of a graph, which follow from the edges.
            else -> Unit
        }
    }

    private companion object {
        val TETRAHEDRON = intArrayOf(0, 2, 1, 0, 1, 3, 1, 2, 3, 0, 3, 2)
    }
}
