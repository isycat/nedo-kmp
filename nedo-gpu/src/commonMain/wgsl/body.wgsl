// What the friction of the body on the cloth holds from one step to the next. alone.wgsl works out the body's push on the
// planes body_planes.wgsl found, and its friction.
//
// A program that starts with this text names how many parts the body has as PARTS.
@group(0) @binding(1) var<storage, read> positions: array<i32>;
@group(0) @binding(2) var<storage, read> origin: array<i32>;
// Two numbers of four for each vertex and part. See body_planes.wgsl.
@group(0) @binding(3) var<storage, read> planes: array<vec4<f32>>;
// For each vertex and part, how far along the body the contact had given when the step began.
@group(0) @binding(4) var<storage, read_write> held: array<f32>;
// Numbers the GPU keeps to decide what to do next. See cells.wgsl.
@group(0) @binding(5) var<storage, read> control: array<u32>;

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

fn held_slide(at: u32) -> vec3<f32> {
    return vec3<f32>(held[at], held[at + 1u], held[at + 2u]);
}

// Once a step has ended: carries what each contact with the body has given over to the next step. A contact that has
// parted keeps nothing.
@compute @workgroup_size(64)
fn body_hold(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    // A step that met a list with no room (the control's second number) keeps nothing new.
    if (v >= scene.cloth || control[1] != 0u) {
        return;
    }
    let moved = way(started(v), point(v));
    for (var part = 0u; part < PARTS; part++) {
        let at = v * PARTS + part;
        let plane = planes[2u * at];
        let along = planes[2u * at + 1u];
        var kept = vec3<f32>();
        if (along.w != 0.0 && plane.w + dot(moved, plane.xyz) < scene.body_radius) {
            kept = kept_slide(held_slide(3u * at) + moved - along.xyz, plane.xyz);
        }
        held[3u * at] = kept.x;
        held[3u * at + 1u] = kept.y;
        held[3u * at + 2u] = kept.z;
    }
}
