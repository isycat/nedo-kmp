// The end of a time step: the cloth is where the solve left it, and its velocity is what took it there.
@group(0) @binding(1) var<storage, read> candidate: array<i32>;
@group(0) @binding(2) var<storage, read_write> origin: array<i32>;
@group(0) @binding(3) var<storage, read_write> velocity: array<f32>;
@group(0) @binding(4) var<storage, read_write> previous_velocity: array<f32>;
// Numbers the GPU keeps to decide what to do next. See cells.wgsl: the second is not zero once a list ran out of
// room, and the eighth counts the time steps taken.
@group(0) @binding(5) var<storage, read_write> control: array<u32>;

fn point(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(candidate[i], candidate[i + 1u], candidate[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(candidate[i + 3u], candidate[i + 4u], candidate[i + 5u])),
    );
}

fn started(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(origin[i], origin[i + 1u], origin[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(origin[i + 3u], origin[i + 4u], origin[i + 5u])),
    );
}

fn put_origin(v: u32, p: Point) {
    let i = 6u * v;
    let bits = bitcast<vec3<i32>>(p.rest);
    origin[i] = p.cell.x;
    origin[i + 1u] = p.cell.y;
    origin[i + 2u] = p.cell.z;
    origin[i + 3u] = bits.x;
    origin[i + 4u] = bits.y;
    origin[i + 5u] = bits.z;
}

@compute @workgroup_size(64)
fn finish(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    // A step that met a list with no room has moved nothing, and is not a step: time has not passed.
    if (v >= scene.points || control[1] != 0u) {
        return;
    }
    if (v == 0u) {
        control[6] += 1u;
    }
    let x = point(v);
    if (v < scene.cloth) {
        let speed = way(started(v), x) / scene.dt;
        for (var axis = 0u; axis < 3u; axis++) {
            previous_velocity[3u * v + axis] = velocity[3u * v + axis];
            velocity[3u * v + axis] = speed[axis];
        }
    }
    put_origin(v, settled(x));
}
