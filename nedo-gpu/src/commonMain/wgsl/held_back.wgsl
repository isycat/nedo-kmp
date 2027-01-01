// Whether the cloth holds the body back. Where the body's triangles are among the possible contacts, the solve carries the body,
// and the body goes no further than the cloth in its way makes room for. Cloth that is hit fast doesn't make it in time.
@group(0) @binding(1) var<storage, read> candidate: array<i32>;
// Where the body is to be when the step ends.
@group(0) @binding(2) var<storage, read> pose: array<i32>;
// See cells.wgsl. The seventh number counts the steps taken, and CONTROL_HIT is the last one that left the body over HIT behind.
@group(0) @binding(3) var<storage, read_write> control: array<u32>;

@compute @workgroup_size(64)
fn held_back(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= scene.points - scene.cloth) {
        return;
    }
    let i = 6u * (scene.cloth + id.x);
    let j = 6u * id.x;
    let at = Point(
        vec3<i32>(candidate[i], candidate[i + 1u], candidate[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(candidate[i + 3u], candidate[i + 4u], candidate[i + 5u])),
    );
    let to = Point(
        vec3<i32>(pose[j], pose[j + 1u], pose[j + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(pose[j + 3u], pose[j + 4u], pose[j + 5u])),
    );
    let behind = way(at, to);
    if (dot(behind, behind) > HIT * HIT) {
        control[CONTROL_HIT] = control[6] + 1u;
    }
}
