// The first guess of a step, kept near enough to the body's surface. Cloth that comes in fast is guessed deep inside the body,
// and may then lack the moves to come back out within the step. So it goes in no deeper than it can come back from in one
// search. The NeDO reference has no such limit. Slow cloth never meets it.
@group(0) @binding(1) var<storage, read> origin: array<i32>;
// Two for each vertex and part: the second is how the body goes in the step. See body_planes.wgsl.
@group(0) @binding(2) var<storage, read> planes: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> pinned: array<u32>;
@group(0) @binding(4) var<storage, read_write> wanted: array<i32>;
// See cells.wgsl. The seventh number counts the steps taken, and CONTROL_HIT is the last one that guessed cloth deeper than HIT in
// the body after going at least STRIKE of that way in this step. Cloth that two parts of the body press between them
// sits deep for many steps and is not hit.
@group(0) @binding(5) var<storage, read_write> control: array<u32>;

fn started(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(origin[i], origin[i + 1u], origin[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(origin[i + 3u], origin[i + 4u], origin[i + 5u])),
    );
}

fn goal(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(wanted[i], wanted[i + 1u], wanted[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(wanted[i + 3u], wanted[i + 4u], wanted[i + 5u])),
    );
}

@compute @workgroup_size(64)
fn shallow(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= scene.cloth || pinned[v] != 0u) {
        return;
    }
    let guess = goal(v);
    let going = way(started(v), guess);
    var out = vec3<f32>();
    var struck = false;
    for (var part = 0u; part < PARTS; part++) {
        let plane = planes[2u * (v * PARTS + part)];
        // Without a plane both are zero.
        let above = plane.w + dot(going + out, plane.xyz);
        let goes_in = dot(planes[2u * (v * PARTS + part) + 1u].xyz - going, plane.xyz);
        struck = struck || (above < -HIT * scene.dt && goes_in > STRIKE * scene.dt);
        if (above < -scene.reach) {
            out -= (above + scene.reach) * plane.xyz;
        }
    }
    if (all(out == vec3<f32>())) {
        return;
    }
    if (struck) {
        control[CONTROL_HIT] = control[6] + 1u;
    }
    let p = Point(guess.cell, guess.rest + out);
    let bits = bitcast<vec3<i32>>(p.rest);
    let i = 6u * v;
    wanted[i] = p.cell.x;
    wanted[i + 1u] = p.cell.y;
    wanted[i + 2u] = p.cell.z;
    wanted[i + 3u] = bits.x;
    wanted[i + 4u] = bits.y;
    wanted[i + 5u] = bits.z;
}
