// The push between the pairs the last search listed, and the friction that holds them: as `pairContact` of
// `ClothEnergy` on the processor. A pair closer than its contact radius is pushed apart along the line between its
// closest points, as hard as a cubic penalty says, and each of its four vertices takes its share of that.
//
// Many pairs share a vertex, so each adds its share to the gradient atomically: see sum.wgsl.
@group(0) @binding(7) var<storage, read_write> gradient: array<Sum>;

fn touched(touch: Touch) {
    let press = press_of(touch);
    if (press.load <= 0.0) {
        return;
    }
    let force = friction_pull(slide_of(touch), press.normal, press.grip) - press.load * press.normal;
    for (var corner = 0u; corner < 4u; corner++) {
        if (touch.ids[corner] < scene.cloth && touch.weights[corner] != 0.0) {
            let share = touch.weights[corner] * force;
            add(3u * touch.ids[corner], share.x);
            add(3u * touch.ids[corner] + 1u, share.y);
            add(3u * touch.ids[corner] + 2u, share.z);
        }
    }
}

@compute @workgroup_size(64)
fn push(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    go_through(id.x / 64u, lane);
}
