// The start of a time step: where each cloth vertex would go by its velocity alone, and the first guess of where it
// ends up. Pinned vertices go where they are held. The body waits where it is while the cloth takes its first guess.
@group(0) @binding(1) var<storage, read> origin: array<i32>;
@group(0) @binding(2) var<storage, read> velocity: array<f32>;
@group(0) @binding(3) var<storage, read> previous_velocity: array<f32>;
@group(0) @binding(4) var<storage, read> pinned: array<u32>;
@group(0) @binding(5) var<storage, read> pins: array<i32>;
@group(0) @binding(6) var<storage, read_write> inertial: array<i32>;
@group(0) @binding(7) var<storage, read_write> wanted: array<i32>;
// What carry.wgsl adds up, which starts from zero.
@group(0) @binding(8) var<storage, read_write> carried: array<i32>;

fn started(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(origin[i], origin[i + 1u], origin[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(origin[i + 3u], origin[i + 4u], origin[i + 5u])),
    );
}

fn pin(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(pins[i], pins[i + 1u], pins[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(pins[i + 3u], pins[i + 4u], pins[i + 5u])),
    );
}

fn put_inertial(v: u32, p: Point) {
    let i = 6u * v;
    let bits = bitcast<vec3<i32>>(p.rest);
    inertial[i] = p.cell.x;
    inertial[i + 1u] = p.cell.y;
    inertial[i + 2u] = p.cell.z;
    inertial[i + 3u] = bits.x;
    inertial[i + 4u] = bits.y;
    inertial[i + 5u] = bits.z;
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
fn predict(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= scene.points) {
        return;
    }
    if (v < arrayLength(&carried)) {
        carried[v] = 0;
    }
    let before = started(v);
    if (v >= scene.cloth) {
        put_wanted(v, before);
        return;
    }
    if (pinned[v] != 0u) {
        put_inertial(v, pin(v));
        put_wanted(v, pin(v));
        return;
    }
    let i = 3u * v;
    var guess = Point(before.cell, before.rest + scene.dt * scene.keep * vec3<f32>(velocity[i], velocity[i + 1u], velocity[i + 2u]));
    put_inertial(v, guess);
    let fall = scene.gravity * scene.dt * scene.dt;
    var drop = 0.0;
    if (scene.start == 1u) {
        // As much of gravity's pull as the cloth was seen to follow in the last step.
        drop = clamp((previous_velocity[i + 1u] - velocity[i + 1u]) * scene.dt, 0.0, fall);
    }
    if (scene.start == 2u) {
        drop = fall;
    }
    guess.rest.y -= drop;
    put_wanted(v, guess);
}
