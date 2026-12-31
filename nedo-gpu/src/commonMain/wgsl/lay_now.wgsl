// Lays out where each vertex is and the way it has gone, in the pass that works out its own forces: alone.wgsl. As
// `lay_touch` in lay.wgsl, but for the boxes, which only sifting needs.
@group(0) @binding(5) var<storage, read_write> moves: array<vec4<f32>>;
// Where each vertex came from.
@group(0) @binding(9) var<storage, read> other: array<i32>;
@group(0) @binding(10) var<storage, read_write> spots: array<vec4<i32>>;

fn gone(v: u32, x: Point) -> vec3<f32> {
    let i = 6u * v;
    let from_there = way(Point(
        vec3<i32>(other[i], other[i + 1u], other[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(other[i + 3u], other[i + 4u], other[i + 5u])),
    ), x);
    spots[v] = spot_of(x);
    moves[v] = vec4<f32>(from_there, 0.0);
    return from_there;
}
