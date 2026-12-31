// Smoothed Coulomb friction, as `friction_work` of the NeDO reference (Apache 2.0, see third-party/nedo): the pull
// against a contact that has slid by `slide`, under a grip of the friction coefficient times the contact's load.
// Below the scene's sliding distance the pull rises smoothly from zero, and beyond it the pull is the grip. Sliding
// along the contact's direction `normal` does not count.
fn friction_pull(slide: vec3<f32>, normal: vec3<f32>, grip: f32) -> vec3<f32> {
    let across = slide - dot(slide, normal) * normal;
    let distance = length(across);
    if (distance <= 0.0) {
        return vec3<f32>();
    }
    let ratio = min(distance / scene.slide, 1.0);
    let pull = select(grip * ratio * (2.0 - ratio), grip, distance >= scene.slide);
    return pull * across / distance;
}

// What a contact that has slid by `slide` keeps for the next step: the part across its direction, cut to the scene's
// sliding distance, so that the friction that held it goes on holding it.
fn kept_slide(slide: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    let across = slide - dot(slide, normal) * normal;
    let distance = length(across);
    if (distance > scene.slide) {
        return across * (scene.slide / distance);
    }
    return across;
}
