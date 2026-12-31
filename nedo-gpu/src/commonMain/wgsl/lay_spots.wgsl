// Lays out where each vertex is and the way it has gone since the step began, for the pairs the last move was sifted for:
// `lay_touch` in lay.wgsl without what sifting anew takes.
@group(0) @binding(1) var<storage, read> positions: array<i32>;
@group(0) @binding(2) var<storage, read> other: array<i32>;
@group(0) @binding(3) var<storage, read_write> spots: array<vec4<i32>>;
@group(0) @binding(4) var<storage, read_write> moves: array<vec4<f32>>;

@compute @workgroup_size(64)
fn lay_spots(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= scene.points) {
        return;
    }
    let i = 6u * v;
    let x = Point(
        vec3<i32>(positions[i], positions[i + 1u], positions[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(positions[i + 3u], positions[i + 4u], positions[i + 5u])),
    );
    let start = Point(
        vec3<i32>(other[i], other[i + 1u], other[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(other[i + 3u], other[i + 4u], other[i + 5u])),
    );
    spots[v] = spot_of(x);
    moves[v] = vec4<f32>(way(start, x), 0.0);
}
