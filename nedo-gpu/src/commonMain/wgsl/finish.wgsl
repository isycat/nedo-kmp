// The end of a time step: the cloth is where the solve left it, and its velocity is what took it there.
@group(0) @binding(1) var<storage, read> candidate: array<i32>;
@group(0) @binding(2) var<storage, read_write> origin: array<i32>;
@group(0) @binding(3) var<storage, read_write> velocity: array<f32>;
// Behind it is kept what the optimizer remembers, for a step that has to be taken again: the last gradient, the last step and the
// step scale. See GpuOptimizer.kt.
@group(0) @binding(4) var<storage, read_write> previous_velocity: array<f32>;
// Numbers the GPU keeps to decide what to do next. See cells.wgsl: the second is not zero once a list ran out of
// room, and the eighth counts the time steps taken.
// The sixteenth is the last step after which any cloth was fast.
@group(0) @binding(5) var<storage, read_write> control: array<u32>;
@group(0) @binding(6) var<storage, read> last_gradient: array<f32>;
@group(0) @binding(7) var<storage, read> last_update: array<f32>;
@group(0) @binding(8) var<storage, read> state: array<f32>;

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
        for (var axis = 0u; axis < 3u; axis++) {
            previous_velocity[9u * scene.cloth + axis] = state[axis];
        }
    }
    let x = point(v);
    if (v < scene.cloth) {
        let went = way(started(v), x);
        let speed = went / scene.dt;
        if (dot(speed, speed) > FAST * FAST) {
            // Whether this step is counted yet or not does not matter to who reads it, nor which of the fast ones writes last.
            control[15] = control[6] + 1u;
        }
        for (var axis = 0u; axis < 3u; axis++) {
            previous_velocity[3u * v + axis] = velocity[3u * v + axis];
            velocity[3u * v + axis] = speed[axis];
            previous_velocity[3u * (scene.cloth + v) + axis] = last_gradient[3u * v + axis];
            previous_velocity[3u * (2u * scene.cloth + v) + axis] = last_update[3u * v + axis];
        }
    }
    put_origin(v, settled(x));
}
