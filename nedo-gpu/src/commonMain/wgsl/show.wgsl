// What is shown of the cloth: for every vertex a renderer draws, where it is and which way the cloth faces there, as
// the first 16 bytes of the renderer's vertex: the position as three floats, and the normal folded onto an octahedron
// as two signed 16-bit numbers.
//
// A drawn vertex stands for one vertex of the solver. A welded seam is one vertex of the solver and a drawn vertex
// on each side of it, each with its own place in the pattern, and both get the solver vertex's normal, so the cloth
// is shaded smoothly across the seam.
//
// What is shown may lie between two solved states, or ahead of the last one: `view` holds the share of the way back
// to the state before the last step, and the seconds to carry each vertex on by its velocity. It is for the eye only.
// Nothing reads it back into the solve.
@group(0) @binding(1) var<storage, read> positions: array<i32>;
@group(0) @binding(2) var<storage, read> origin: array<i32>;
@group(0) @binding(3) var<storage, read> velocity: array<f32>;
@group(0) @binding(4) var<storage, read> view: array<f32>;
// The triangles of the whole mesh. See cells.wgsl.
@group(0) @binding(5) var<storage, read> net: array<u32>;
// For each vertex of the cloth, the triangles round it: rows, then their entries.
@group(0) @binding(6) var<storage, read> fans: array<u32>;
// For each drawn vertex, the vertex of the solver it stands for.
@group(0) @binding(7) var<storage, read> skin: array<u32>;
@group(0) @binding(8) var<storage, read_write> shown: array<u32>;

fn point(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(positions[i], positions[i + 1u], positions[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(positions[i + 3u], positions[i + 4u], positions[i + 5u])),
    );
}

fn started(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(origin[i], origin[i + 1u], origin[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(origin[i + 3u], origin[i + 4u], origin[i + 5u])),
    );
}

fn speed(v: u32) -> vec3<f32> {
    return vec3<f32>(velocity[3u * v], velocity[3u * v + 1u], velocity[3u * v + 2u]);
}

// The way from vertex a to vertex b as they are shown. Worked out from the ways between them, not from where each
// is shown, so that a small triangle far from the origin keeps its shape.
fn shown_way(a: u32, b: u32) -> vec3<f32> {
    return (1.0 - view[0]) * way(point(a), point(b)) + view[0] * way(started(a), started(b)) + view[1] * (speed(b) - speed(a));
}

// A direction folded onto an octahedron, as the renderer unfolds it: x and z over the sum of the three sizes, and
// below the horizon turned outward past the octahedron's rim.
fn folded(n: vec3<f32>) -> vec2<f32> {
    let sum = abs(n.x) + abs(n.y) + abs(n.z);
    if (sum <= 0.0) {
        return vec2<f32>();
    }
    let flat = n.xz / sum;
    if (n.y >= 0.0) {
        return flat;
    }
    return (vec2<f32>(1.0) - abs(flat.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), flat >= vec2<f32>());
}

@compute @workgroup_size(64)
fn show(@builtin(global_invocation_id) id: vec3<u32>) {
    let drawn = id.x;
    if (drawn >= arrayLength(&skin)) {
        return;
    }
    let v = skin[drawn];
    let x = point(v);
    let place = coordinates(x) - view[0] * way(started(v), x) + view[1] * speed(v);
    // Every triangle round the vertex adds its normal, as long as its area: large triangles count for more.
    var normal = vec3<f32>();
    for (var n = fans[v]; n < fans[v + 1u]; n++) {
        let corners = net[NET_FACES] + 3u * fans[scene.cloth + 1u + n];
        normal += cross(shown_way(net[corners], net[corners + 1u]), shown_way(net[corners], net[corners + 2u]));
    }
    let fold = vec2<i32>(round(clamp(folded(normal), vec2<f32>(-1.0), vec2<f32>(1.0)) * 32767.0));
    let bits = bitcast<vec3<u32>>(place);
    shown[4u * drawn] = bits.x;
    shown[4u * drawn + 1u] = bits.y;
    shown[4u * drawn + 2u] = bits.z;
    shown[4u * drawn + 3u] = (bitcast<u32>(fold.x) & 0xffffu) | (bitcast<u32>(fold.y) << 16u);
}
