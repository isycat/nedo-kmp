// The part of the step energy's gradient that each cloth vertex has by itself, and the pulls written down for it: inertia,
// gravity, the vertex's stay, and the body's push away from the planes body_planes.wgsl found, with the friction that
// holds it on them. One pass, as `vertex_gradient` of `nedo/energy/kernels.py` of the NeDO reference; the body terms
// follow its `nedo/energy/contact.py` (Apache 2.0, see third-party/nedo).
//
// A program that starts with this text names how many parts the body has as PARTS: none where there is no body. What it
// has of a vertex's mass and pulls is up to own_mass.wgsl or gather.wgsl, of the pushes between pairs to
// pushed.wgsl or push_later.wgsl, and the way a vertex has gone to laid.wgsl or lay_now.wgsl.
@group(0) @binding(1) var<storage, read> positions: array<i32>;
@group(0) @binding(2) var<storage, read> inertial: array<i32>;
// Six numbers per vertex when anything is stayed: the axis it is stayed along, its height along that axis, its share
// of its group and the group's number. Then what stay.wgsl reads and writes of each group.
@group(0) @binding(4) var<storage, read> stays: array<f32>;
// Two numbers of four for each vertex and part. See body_planes.wgsl.
@group(0) @binding(6) var<storage, read> planes: array<vec4<f32>>;
// For each vertex and part, how far along the body the contact had given when the step began.
@group(0) @binding(7) var<storage, read> held: array<f32>;
@group(0) @binding(8) var<storage, read_write> gradient: array<f32>;

fn point(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(positions[i], positions[i + 1u], positions[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(positions[i + 3u], positions[i + 4u], positions[i + 5u])),
    );
}

fn carried(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(inertial[i], inertial[i + 1u], inertial[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(inertial[i + 3u], inertial[i + 4u], inertial[i + 5u])),
    );
}

fn held_slide(at: u32) -> vec3<f32> {
    return vec3<f32>(held[at], held[at + 1u], held[at + 2u]);
}

fn body_push(v: u32, moved: vec3<f32>) -> vec3<f32> {
    var g = vec3<f32>();
    for (var part = 0u; part < PARTS; part++) {
        let at = v * PARTS + part;
        let plane = planes[2u * at];
        let along = planes[2u * at + 1u];
        if (along.w == 0.0) {
            continue;
        }
        let penetration = max(scene.body_radius - plane.w - dot(moved, plane.xyz), 0.0);
        let load = scene.body_stiffness * (penetration / scene.body_radius) * penetration;
        if (load <= 0.0) {
            continue;
        }
        g += friction_pull(held_slide(3u * at) + moved - along.xyz, plane.xyz, scene.body_friction * load) - load * plane.xyz;
    }
    return g;
}

@compute @workgroup_size(64)
fn alone(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= scene.cloth) {
        return;
    }
    let mass = mass_of(v);
    let x = point(v);
    var g = mass / (scene.dt * scene.dt) * way(carried(v), x) + body_push(v, gone(v, x));
    g.y += scene.gravity * mass;
    if (scene.stay_groups > 0u) {
        let s = 6u * v;
        let pull = stays[6u * scene.cloth + 2u * scene.stay_groups + u32(stays[s + 5u])];
        g += pull * stays[s + 4u] * vec3<f32>(stays[s], stays[s + 1u], stays[s + 2u]);
    }
    g += pulls_on(v) + pushes_on(v);
    gradient[3u * v] = g.x;
    gradient[3u * v + 1u] = g.y;
    gradient[3u * v + 2u] = g.z;
}
