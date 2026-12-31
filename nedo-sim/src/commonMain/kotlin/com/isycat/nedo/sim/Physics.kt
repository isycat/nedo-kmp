package com.isycat.nedo.sim

/**
 * The time step and the contact values of a simulation. The defaults are the NeDO reference's, the values its published
 * weights were trained with.
 *
 * @property dt the time step, s.
 * @property gravity m/s², pulling along -y.
 * @property dampingRate how fast velocity decays between steps, 1/s. Zero keeps all of it.
 * @property bodyContactRadius the distance from the body at which cloth starts to be pushed away, m.
 * @property bodyContactStiffness N/m.
 * @property clothContactRadius the distance between two pieces of cloth at which they start to push apart, m.
 * @property clothContactStiffness N/m.
 * @property bodyFriction friction coefficient of cloth on the body.
 * @property clothFriction friction coefficient of cloth on cloth.
 * @property frictionSpeed the sliding speed below which friction fades to zero, m/s.
 * @property frictionHolds whether a contact with the body remembers how far it has given since it last slid freely.
 * Off, as in the reference, friction only resists movement within one step, so cloth that friction should hold still
 * creeps, at up to [frictionSpeed]. On, a resting contact gives by less than `frictionSpeed * dt` and then holds.
 * @property edgeEpsilon the squared length below which an edge counts as a point in closest-point queries, m².
 */
public data class Physics(
    val dt: Double = 1.0 / 300.0,
    val gravity: Double = 9.81,
    val dampingRate: Double = 0.0,
    val bodyContactRadius: Double = 0.002,
    val bodyContactStiffness: Double = 1000.0,
    val clothContactRadius: Double = 0.002,
    val clothContactStiffness: Double = 1000.0,
    val bodyFriction: Double = 0.6,
    val clothFriction: Double = 0.6,
    val frictionSpeed: Double = 0.01,
    val frictionHolds: Boolean = false,
    val edgeEpsilon: Double = 1e-5,
)
