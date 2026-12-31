// Once a step has ended: carries what each pair in contact has given over to the next step, as `holdPairs` of
// `ClothEnergy` on the processor. A pair that has given less than the sliding distance keeps all of it, so the
// friction that held it goes on holding it. One that has slid further keeps the sliding distance, in the direction
// it slid. One that has parted keeps nothing. This is what makes friction hold resting cloth rather than slow it.
//
// What is kept goes into a table that was emptied for it. See holds.wgsl.
@group(0) @binding(7) var<storage, read_write> keeping: array<atomic<u32>>;

fn touched(touch: Touch) {
    let press = press_of(touch);
    if (press.load <= 0.0) {
        return;
    }
    let given = kept_slide(slide_of(touch), press.normal);
    if (all(given == vec3<f32>())) {
        return;
    }
    hold_put(touch.key, bitcast<vec3<u32>>(given));
}

@compute @workgroup_size(64)
fn keep(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    go_through(id.x / 64u, lane);
}
