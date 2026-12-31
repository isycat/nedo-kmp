// Places a body whose movement was recorded: each vertex on the straight way between two recorded poses.
// The poses one after another, three coordinates per vertex, m.
@group(0) @binding(1) var<storage, read> recorded: array<f32>;
// Where the two poses start, in vertices, and the bits of the share of the way from one to the other.
@group(0) @binding(2) var<storage, read> moment: array<u32>;
@group(0) @binding(3) var<storage, read_write> pose: array<i32>;

fn posed(v: u32) -> Point {
    let i = 3u * v;
    return settled(Point(vec3<i32>(), vec3<f32>(recorded[i], recorded[i + 1u], recorded[i + 2u])));
}

fn put_pose(v: u32, p: Point) {
    let i = 6u * v;
    let bits = bitcast<vec3<i32>>(p.rest);
    pose[i] = p.cell.x;
    pose[i + 1u] = p.cell.y;
    pose[i + 2u] = p.cell.z;
    pose[i + 3u] = bits.x;
    pose[i + 4u] = bits.y;
    pose[i + 5u] = bits.z;
}

@compute @workgroup_size(64)
fn motion(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= arrayLength(&pose) / 6u) {
        return;
    }
    let start = posed(moment[0] + v);
    let end = posed(moment[1] + v);
    put_pose(v, settled(Point(start.cell, start.rest + bitcast<f32>(moment[2]) * way(start, end))));
}
