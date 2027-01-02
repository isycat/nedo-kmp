package com.isycat.nedo.parcel

import com.isycat.nedo.sim.ClothModel
import com.isycat.nedo.sim.Collider
import com.isycat.nedo.sim.OptimizerWeights
import com.isycat.nedo.sim.Physics
import com.isycat.nedo.sim.SolverSettings
import com.isycat.nedo.sim.Stage
import com.isycat.nedo.sim.Start
import com.isycat.nedo.sim.Stays
import com.isycat.nedo.sim.Stitches
import com.isycat.nedo.sim.Topology

// How what a simulation is made of is packed, each beside how it is unpacked. ParcelTest notices a value added to one of
// these classes and forgotten here.

internal fun Packer.add(physics: Physics) {
    add(physics.dt)
    add(physics.gravity)
    add(physics.dampingRate)
    add(physics.bodyContactRadius)
    add(physics.bodyContactStiffness)
    add(physics.clothContactRadius)
    add(physics.clothContactStiffness)
    add(physics.bodyFriction)
    add(physics.clothFriction)
    add(physics.frictionSpeed)
    add(physics.frictionHolds)
    add(physics.edgeEpsilon)
}

internal fun Unpacker.physics(): Physics = Physics(
    dt = double(),
    gravity = double(),
    dampingRate = double(),
    bodyContactRadius = double(),
    bodyContactStiffness = double(),
    clothContactRadius = double(),
    clothContactStiffness = double(),
    bodyFriction = double(),
    clothFriction = double(),
    frictionSpeed = double(),
    frictionHolds = boolean(),
    edgeEpsilon = double(),
)

internal fun Packer.add(settings: SolverSettings) {
    add(settings.iterations)
    add(settings.tolerance)
    add(settings.queryRadius)
    add(settings.filterRings)
    add(settings.gamma)
    add(settings.start.ordinal)
    add(settings.selfContact)
    add(settings.reuseContacts)
    add(settings.bodyAsPlanes)
    add(settings.exactRepeats)
    add(settings.hitIterations)
    add(settings.coarse)
}

internal fun Unpacker.settings(): SolverSettings = SolverSettings(
    iterations = int(),
    tolerance = double(),
    queryRadius = double(),
    filterRings = int(),
    gamma = double(),
    start = Start.entries[int()],
    selfContact = boolean(),
    reuseContacts = boolean(),
    bodyAsPlanes = boolean(),
    exactRepeats = boolean(),
    hitIterations = int(),
    coarse = int(),
)

internal fun Packer.add(model: ClothModel) {
    add(model.vertexCount)
    add(model.topology.faces)
    add(model.restInverse)
    add(model.faceArea)
    add(model.faceShear)
    add(model.faceBulk)
    add(model.hingeWeight)
    add(model.hingeRestAngle)
    add(model.mass)
    add(model.pinned)
    val stitches = model.stitches
    add(stitches.indices)
    add(stitches.ratio)
    add(stitches.stiffness)
    add(stitches.rest)
    add(stitches.limit)
    val stays = model.stays
    add(stays.axis)
    add(stays.height)
    add(stays.weight)
    add(stays.group)
    add(stays.limit)
    add(stays.reach)
}

internal fun Unpacker.model(): ClothModel = ClothModel(
    topology = Topology.of(int(), ints()),
    restInverse = doubles(),
    faceArea = doubles(),
    faceShear = doubles(),
    faceBulk = doubles(),
    hingeWeight = doubles(),
    hingeRestAngle = doubles(),
    mass = doubles(),
    pinned = booleans(),
    stitches = Stitches(indices = ints(), ratio = doubles(), stiffness = double(), rest = doubles(), limit = double()),
    stays = Stays(axis = doubles(), height = doubles(), weight = doubles(), group = ints(), limit = doubles(), reach = doubles()),
)

/** A collider, or that there is none. */
internal fun Packer.add(collider: Collider?) {
    add(collider != null)
    if (collider == null) return
    add(collider.topology.faces)
    add(collider.current)
    add(collider.next)
}

internal fun Unpacker.collider(): Collider? {
    if (!boolean()) return null
    val faces = ints()
    val current = doubles()
    return Collider(current, faces).also { it.moveTo(doubles()) }
}

internal fun Packer.add(stage: Stage) {
    add(stage.model)
    add(stage.physics)
    add(stage.settings)
    add(stage.positions)
    add(stage.collider)
    add(stage.pairContactStiffness)
}

internal fun Unpacker.stage(): Stage = Stage(
    model = model(),
    physics = physics(),
    settings = settings(),
    positions = doubles(),
    collider = collider(),
    pairContactStiffness = double(),
)

internal fun Packer.add(weights: OptimizerWeights) {
    add(weights.width)
    add(weights.depth)
    add(weights.initialScale)
    add(weights.tensors.size)
    for ((name, values) in weights.tensors) {
        add(name)
        add(values)
    }
}

internal fun Unpacker.weights(): OptimizerWeights = OptimizerWeights(
    width = int(),
    depth = int(),
    initialScale = double(),
    tensors = buildMap { repeat(int()) { put(text(), floats()) } },
)
