// Adds the pushes between pairs, which push.wgsl added up in whole numbers, to the gradient: where a run is to repeat exactly on
// a GPU that has no room for them among the buffers of alone.wgsl. See sum_in_steps.wgsl.
@group(0) @binding(1) var<storage, read_write> pushed: array<i32>;
@group(0) @binding(2) var<storage, read_write> gradient: array<f32>;

@compute @workgroup_size(64)
fn settle(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= scene.cloth) {
        return;
    }
    let push = take_pushes(v);
    for (var axis = 0u; axis < 3u; axis++) {
        gradient[3u * v + axis] += push[axis];
    }
}
