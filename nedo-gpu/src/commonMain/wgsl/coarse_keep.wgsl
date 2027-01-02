// The end of a step: what the optimizer of the coarser cloth goes on with is kept, unless the step has to be taken again. See finish.wgsl.
@group(0) @binding(1) var<storage, read> state: array<f32>;
@group(0) @binding(2) var<storage, read> control: array<u32>;
@group(0) @binding(3) var<storage, read_write> kept: array<f32>;

@compute @workgroup_size(1)
fn coarse_keep() {
    if (control[1] != 0u) {
        return;
    }
    for (var axis = 0u; axis < 3u; axis++) {
        kept[axis] = state[axis];
    }
}
