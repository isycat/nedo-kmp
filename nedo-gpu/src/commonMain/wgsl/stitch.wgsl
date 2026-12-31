// Stitches: each thread pulls a vertex onto a point of an edge while it is longer than its rest length, as hard as
// its stretch asks for and no harder than the scene's limit.
//
// Its three corners follow the triangles' and the hinges' corners. Where the pulls go is up to `give`: see give_now.wgsl
// and give_later.wgsl. A thread can be as long as the scene, so it is measured between points and not between spots.
@group(0) @binding(1) var<storage, read> positions: array<i32>;
// Three vertices per stitch: the one pulled, then the two ends of the edge it is pulled onto.
@group(0) @binding(2) var<storage, read> stitches: array<u32>;
// Two numbers per stitch: where on the edge it ends, from 0 to 1, and the length below which it is slack.
@group(0) @binding(3) var<storage, read> rest: array<f32>;
fn point(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(positions[i], positions[i + 1u], positions[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(positions[i + 3u], positions[i + 4u], positions[i + 5u])),
    );
}

@compute @workgroup_size(64)
fn stitch(@builtin(global_invocation_id) id: vec3<u32>) {
    let s = id.x;
    if (s >= scene.stitches) {
        return;
    }
    let base = 3u * scene.faces + 4u * scene.hinges + 3u * s;
    let ratio = rest[2u * s];
    let ids = vec3<u32>(stitches[3u * s], stitches[3u * s + 1u], stitches[3u * s + 2u]);
    let xj = point(ids.y);
    let thread = way(xj, point(ids.x)) - ratio * way(xj, point(ids.z));
    let size = length(thread);
    let over = size - rest[2u * s + 1u];
    var pull = vec3<f32>();
    if (over > 0.0) {
        pull = min(scene.stitch_stiffness * over, scene.stitch_limit) / size * thread;
    }
    give(base, ids.x, pull);
    give(base + 1u, ids.y, -(1.0 - ratio) * pull);
    give(base + 2u, ids.z, -ratio * pull);
}
