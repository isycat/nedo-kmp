// The end of a proposal where matrix cores work, after pool_total.wgsl. The proposed step of each vertex: its raw direction
// squashed and scaled by the step scale. The optimizer also remembers this gradient and this step for its next proposal.
@group(0) @binding(1) var<storage, read> raw: array<f32>;
@group(0) @binding(2) var<storage, read> gradient: array<f32>;
@group(0) @binding(3) var<storage, read> pinned: array<u32>;
@group(0) @binding(4) var<storage, read> state: array<f32>;
@group(0) @binding(5) var<storage, read_write> update: array<f32>;
@group(0) @binding(6) var<storage, read_write> last_gradient: array<f32>;
@group(0) @binding(7) var<storage, read_write> last_update: array<f32>;
// While its second number is not zero nothing moves, and the optimizer's memory stays as it is.
@group(0) @binding(8) var<storage, read> control: array<u32>;

@compute @workgroup_size(64)
fn apply(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= scene.cloth) {
        return;
    }
    let remembers = control[1] == 0u;
    for (var axis = 0u; axis < 3u; axis++) {
        let i = 3u * v + axis;
        let stride = exp(state[axis]) * safe_tanh(raw[i]);
        update[i] = stride;
        if (remembers) {
            last_update[i] = stride;
            last_gradient[i] = select(gradient[i], 0.0, pinned[v] != 0u);
        }
    }
}
