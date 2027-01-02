// A single invocation that decides, before the first proposal, whether the step gets more proposals than usual: cloth was hit fast
// in it, as shallow.wgsl saw, or not long before. What a hit does to the cloth takes several steps to settle.
//
// The number is not zero in a step that gets them.
@group(0) @binding(1) var<storage, read_write> hit: array<u32>;
@group(0) @binding(2) var<storage, read> control: array<u32>;

@compute @workgroup_size(1)
fn weigh_hit() {
    let last = control[CONTROL_HIT];
    hit[0] = select(0u, 1u, last != 0u && f32(control[6] + 1u - last) * scene.dt < HIT_FOR * 0.999999);
}
