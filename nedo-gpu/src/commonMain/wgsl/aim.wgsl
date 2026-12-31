// Where each vertex is asked to go after a proposal: a cloth vertex by the proposed step, or where it is held if it
// is pinned, and a body vertex where the body is going.
@group(0) @binding(1) var<storage, read> candidate: array<i32>;
@group(0) @binding(2) var<storage, read> update: array<f32>;
@group(0) @binding(3) var<storage, read> inertial: array<i32>;
@group(0) @binding(4) var<storage, read> pinned: array<u32>;
// Where the body is going during this step, one position per body vertex.
@group(0) @binding(5) var<storage, read> pose: array<i32>;
@group(0) @binding(6) var<storage, read_write> wanted: array<i32>;

fn point(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(candidate[i], candidate[i + 1u], candidate[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(candidate[i + 3u], candidate[i + 4u], candidate[i + 5u])),
    );
}

fn carried(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(inertial[i], inertial[i + 1u], inertial[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(inertial[i + 3u], inertial[i + 4u], inertial[i + 5u])),
    );
}

fn body_point(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(pose[i], pose[i + 1u], pose[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(pose[i + 3u], pose[i + 4u], pose[i + 5u])),
    );
}

fn put_wanted(v: u32, p: Point) {
    let i = 6u * v;
    let bits = bitcast<vec3<i32>>(p.rest);
    wanted[i] = p.cell.x;
    wanted[i + 1u] = p.cell.y;
    wanted[i + 2u] = p.cell.z;
    wanted[i + 3u] = bits.x;
    wanted[i + 4u] = bits.y;
    wanted[i + 5u] = bits.z;
}

@compute @workgroup_size(64)
fn aim(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= scene.points) {
        return;
    }
    if (v >= scene.cloth) {
        put_wanted(v, body_point(v - scene.cloth));
    } else if (pinned[v] != 0u) {
        put_wanted(v, carried(v));
    } else {
        let x = point(v);
        put_wanted(v, Point(x.cell, x.rest + vec3<f32>(update[3u * v], update[3u * v + 1u], update[3u * v + 2u])));
    }
}
