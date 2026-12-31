// Where finish_proposal.wgsl puts the step it proposes for a vertex: into `update`, for `aim` to add on, and into the
// optimizer's memory.
@group(0) @binding(7) var<storage, read_write> update: array<f32>;
@group(0) @binding(8) var<storage, read_write> last_update: array<f32>;

fn propose(v: u32, stride: vec3<f32>, remembers: bool) {
    for (var axis = 0u; axis < 3u; axis++) {
        update[3u * v + axis] = stride[axis];
        if (remembers) {
            last_update[3u * v + axis] = stride[axis];
        }
    }
}
