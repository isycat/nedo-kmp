// Where finish_proposal.wgsl puts the step it proposes for a vertex when a solver follows: straight to where the vertex
// is wanted, which saves aim.wgsl. The solver writes down the step that is taken, so the optimizer's memory of it is not
// written here.
@group(0) @binding(7) var<storage, read> candidate: array<i32>;
@group(0) @binding(8) var<storage, read> inertial: array<i32>;
@group(0) @binding(9) var<storage, read> pinned: array<u32>;
@group(0) @binding(10) var<storage, read_write> wanted: array<i32>;

fn propose(v: u32, stride: vec3<f32>, remembers: bool) {
    let i = 6u * v;
    let held = pinned[v] != 0u;
    for (var axis = 0u; axis < 3u; axis++) {
        wanted[i + axis] = select(candidate[i + axis], inertial[i + axis], held);
        wanted[i + 3u + axis] = select(bitcast<i32>(bitcast<f32>(candidate[i + 3u + axis]) + stride[axis]), inertial[i + 3u + axis], held);
    }
}
