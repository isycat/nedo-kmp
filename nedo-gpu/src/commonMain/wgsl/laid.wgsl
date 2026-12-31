// The way each vertex has gone since the step began, as lay.wgsl has left it for alone.wgsl.
@group(0) @binding(5) var<storage, read> moves: array<vec4<f32>>;

fn gone(v: u32, x: Point) -> vec3<f32> {
    return moves[v].xyz;
}
