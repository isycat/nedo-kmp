// The first guess of a body that the solve carries: every vertex goes the way that its pose goes in the step, from where it is.
// One that cloth has held back so far stays as far behind as it was, and only the proposals after it bring it nearer to its pose.
// The cloth that holds it goes that way too as a rule, so there is room for it, where the whole way back seldom has any, and a
// move that is cut short is cut short as a whole.
@group(0) @binding(1) var<storage, read> pose: array<i32>;
// Where the body was to be when the step began.
@group(0) @binding(2) var<storage, read> last_pose: array<i32>;
@group(0) @binding(3) var<storage, read> origin: array<i32>;
@group(0) @binding(4) var<storage, read_write> wanted: array<i32>;
// Behind the cloth's vertices, where the body was to be when the step began, for commit.wgsl.
@group(0) @binding(5) var<storage, read_write> inertial: array<i32>;

fn point(cell: vec3<i32>, rest: vec3<i32>) -> Point {
    return Point(cell, bitcast<vec3<f32>>(rest));
}

@compute @workgroup_size(64)
fn set_off(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= scene.points - scene.cloth) {
        return;
    }
    let i = 6u * (scene.cloth + id.x);
    let j = 6u * id.x;
    let to = point(vec3<i32>(pose[j], pose[j + 1u], pose[j + 2u]), vec3<i32>(pose[j + 3u], pose[j + 4u], pose[j + 5u]));
    let due = point(
        vec3<i32>(last_pose[j], last_pose[j + 1u], last_pose[j + 2u]),
        vec3<i32>(last_pose[j + 3u], last_pose[j + 4u], last_pose[j + 5u]),
    );
    let at = point(
        vec3<i32>(origin[i], origin[i + 1u], origin[i + 2u]),
        vec3<i32>(origin[i + 3u], origin[i + 4u], origin[i + 5u]),
    );
    let end = settled(Point(to.cell, to.rest + way(due, at)));
    let bits = bitcast<vec3<i32>>(end.rest);
    for (var axis = 0u; axis < 3u; axis++) {
        wanted[i + axis] = end.cell[axis];
        wanted[i + 3u + axis] = bits[axis];
        inertial[i + axis] = last_pose[j + axis];
        inertial[i + 3u + axis] = last_pose[j + 3u + axis];
    }
}
