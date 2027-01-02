// The start of a search: picks where every vertex is looked for. That is not where it is but ahead of it, on the way its
// velocity takes it this step. A list holds good while every vertex stays within the scene's reach of where it was looked
// for, whatever that point was, so here a vertex has all of that reach left around where it is expected to end up. The
// NeDO reference searches where the cloth is, and searches again on the way.
@group(0) @binding(1) var<storage, read> candidate: array<i32>;
// The first guess of where the step takes each vertex, which for the cloth is about where its own velocity does.
@group(0) @binding(2) var<storage, read> wanted: array<i32>;
@group(0) @binding(3) var<storage, read_write> reference: array<i32>;
// Where the step's own velocity takes each cloth vertex, and where the step began.
@group(0) @binding(4) var<storage, read> inertial: array<i32>;
@group(0) @binding(5) var<storage, read> origin: array<i32>;
// See carry.wgsl.
@group(0) @binding(6) var<storage, read> carried: array<i32>;

// See cells.wgsl.
@group(0) @binding(7) var<storage, read> control: array<u32>;

// The share of its room that a vertex may be behind the point it is looked for at.
const LEAD: f32 = 0.95;

fn point(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(candidate[i], candidate[i + 1u], candidate[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(candidate[i + 3u], candidate[i + 4u], candidate[i + 5u])),
    );
}

fn guessed(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(wanted[i], wanted[i + 1u], wanted[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(wanted[i + 3u], wanted[i + 4u], wanted[i + 5u])),
    );
}

fn thrown(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(inertial[i], inertial[i + 1u], inertial[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(inertial[i + 3u], inertial[i + 4u], inertial[i + 5u])),
    );
}

fn started(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(origin[i], origin[i + 1u], origin[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(origin[i + 3u], origin[i + 4u], origin[i + 5u])),
    );
}

fn summed(number: u32) -> i32 {
    return carried[number];
}

// The least level that lets the vertex go on at its velocity for as many steps as the search is to last.
fn level(v: u32) -> i32 {
    let steps = steps_to_last();
    // A body goes to its pose, which is what is wanted of it throughout the step.
    var end = guessed(v);
    if (v < scene.cloth) {
        end = thrown(v);
    }
    let shares = f32(steps) * length(way(started(v), end) - along()) / scene.reach;
    return min(i32(ceil(log2(max(shares, 1.0)))), i32(LEVELS) - 1);
}

fn put_reference(v: u32, p: Point, level: i32) {
    reference[level_at(v)] = level;
    let i = 6u * v;
    let bits = bitcast<vec3<i32>>(p.rest);
    reference[i] = p.cell.x;
    reference[i + 1u] = p.cell.y;
    reference[i + 2u] = p.cell.z;
    reference[i + 3u] = bits.x;
    reference[i + 4u] = bits.y;
    reference[i + 5u] = bits.z;
}

fn look_ahead(v: u32) {
    var at = point(v);
    let ahead = way(at, guessed(v));
    let far = length(ahead);
    var own = level(v);
    if (few_are_fast()) {
        // The room ahead of the point it is looked for at and the room behind it make up the way. What goes further than all of it
        // is searched for again on the way.
        let rooms = far / ((1.0 + LEAD) * scene.reach);
        own = max(own, min(i32(ceil(log2(max(rooms, 1.0)))), i32(LEVELS) - 1));
    }
    at.rest += ahead * min(1.0, LEAD * (scene.reach + extra_room(u32(own))) / max(far, TINY));
    put_reference(v, at, own);
}

// Whether the search is for this vertex: for all, or for only the few that have used up most of their room, and those that an earlier
// such search was for. See few.wgsl.
fn is_looked_for(v: u32) -> bool {
    return v < scene.points && (control[CONTROL_IS_FEW] == 0u || (reference[level_at(v)] & (AGAIN | SPENT)) != 0);
}

fn note_again(v: u32) {
    if (control[CONTROL_IS_FEW] != 0u) {
        reference[level_at(v)] |= AGAIN;
    }
}

@compute @workgroup_size(64)
fn foresee(@builtin(global_invocation_id) id: vec3<u32>) {
    if (is_looked_for(id.x)) {
        look_ahead(id.x);
        note_again(id.x);
    }
}

// The start of a search between proposals: every vertex is looked for where it is. What stopped it there may be the body, and
// it must be free to go back as far as on.
@compute @workgroup_size(64)
fn stand(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (is_looked_for(v)) {
        put_reference(v, point(v), level(v));
        note_again(v);
    }
}
