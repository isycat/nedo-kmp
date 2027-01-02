// Lays out what the passes over pairs read of each vertex: where it is, how it moves, and a box around it. The first of
// the passes that sift the pairs (sift.wgsl). As `_init_projection` and `build_primitive_boxes` of the NeDO reference.
@group(0) @binding(1) var<storage, read> positions: array<i32>;
// Where each vertex came from, for the pairs that touch, or where it is wanted to go, for a move.
@group(0) @binding(2) var<storage, read> other: array<i32>;
@group(0) @binding(3) var<storage, read> reference: array<i32>;
// Where each vertex is. See spots.wgsl.
@group(0) @binding(4) var<storage, read_write> spots: array<vec4<i32>>;
// The way each vertex moves, and its largest coordinate.
@group(0) @binding(5) var<storage, read_write> moves: array<vec4<f32>>;
// The boxes of all vertices, triangles and edges, each along x, y and z, and two bits: see margins.wgsl.
@group(0) @binding(6) var<storage, read_write> bounds: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read_write> control: array<atomic<u32>>;

fn point(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(positions[i], positions[i + 1u], positions[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(positions[i + 3u], positions[i + 4u], positions[i + 5u])),
    );
}

fn other_point(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(other[i], other[i + 1u], other[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(other[i + 3u], other[i + 4u], other[i + 5u])),
    );
}

fn searched(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(reference[i], reference[i + 1u], reference[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(reference[i + 3u], reference[i + 4u], reference[i + 5u])),
    );
}

// The largest numbers of a workgroup, which one invocation each hands on.
const LARGEST: u32 = 9u;
var<workgroup> largest: array<atomic<u32>, LARGEST>;

fn note(number: u32, value: u32) {
    if (value > 0u) {
        atomicMax(&largest[number], value);
    }
}

// How far vertex v, now at x, has drifted, less its extra room (room.wgsl): the pairs it is in were listed by how far apart they
// were less that.
fn drift_of(v: u32, x: Point) -> vec3<f32> {
    let gone = way(searched(v), x);
    let extra = extra_room(level_in(reference[level_at(v)]));
    return gone * max(1.0 - extra / max(length(gone), TINY), 0.0);
}

fn note_drift(gone: vec3<f32>) {
    note(0u, finely(length(gone)));
    for (var axis = 0u; axis < 3u; axis++) {
        note(1u + axis, finely(gone[axis]));
        note(4u + axis, finely(-gone[axis]));
    }
}

fn hand_on(slots: u32, lane: u32) {
    workgroupBarrier();
    if (lane < LARGEST) {
        let value = atomicLoad(&largest[lane]);
        if (value > 0u) {
            atomicMax(&control[slots + lane], value);
        }
    }
}

fn begin(lane: u32) {
    if (lane < LARGEST) {
        atomicStore(&largest[lane], 0u);
    }
    workgroupBarrier();
}

// Whether the vertex's pairs were searched for again since all were. See few.wgsl.
fn is_again(v: u32) -> bool {
    return (reference[level_at(v)] & AGAIN) != 0;
}

fn put_bounds(v: u32, spot: vec4<i32>, pad: f32, does_move: bool) {
    let grown = coarsely(pad);
    bounds[v] = vec4<u32>(bound(spot.x, 0, 0, grown), bound(spot.y, 0, 0, grown), bound(spot.z, 0, 0, grown), told_of(does_move, is_again(v)));
}

// For the pairs that touch: `other` is where vertices were when the step began, which friction measures from.
@compute @workgroup_size(64)
fn lay_touch(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    begin(lane);
    let v = id.x;
    if (v == 0u) {
        atomicStore(&control[CONTROL_TOUCH + NEAR_VERTEX_PAIRS], 0u);
        atomicStore(&control[CONTROL_TOUCH + NEAR_EDGE_PAIRS], 0u);
    }
    if (v < scene.points) {
        let x = point(v);
        let spot = spot_of(x);
        spots[v] = marked(spot, is_again(v));
        moves[v] = vec4<f32>(way(other_point(v), x), 0.0);
        put_bounds(v, spot, 0.0, true);
        note_drift(drift_of(v, x));
    }
    hand_on(CONTROL_TOUCH, lane);
}

// For a move: `other` is where vertices are wanted.
@compute @workgroup_size(64)
fn lay_move(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    begin(lane);
    let v = id.x;
    if (v == 0u) {
        // Vertices are about to go elsewhere, and what was known of them for the pairs that touch is worked out anew.
        for (var number = 0u; number < DRIFTS; number++) {
            atomicStore(&control[CONTROL_TOUCH + number], 0u);
        }
        atomicStore(&control[CONTROL_FEW], 0u);
        atomicStore(&control[CONTROL_MOVE + NEAR_VERTEX_PAIRS], 0u);
        atomicStore(&control[CONTROL_MOVE + NEAR_EDGE_PAIRS], 0u);
    }
    if (v < scene.points) {
        let x = point(v);
        let spot = spot_of(x);
        let going = way(x, other_point(v));
        let far = length(going);
        let reach = reach_of(coordinates(x));
        spots[v] = marked(spot, is_again(v));
        moves[v] = vec4<f32>(going, reach);
        put_bounds(v, spot, (far + BOX_MARGINS * margin_at(reach)) * SLACK + BOX_REACH * reach, far > 0.0);
        // The way there lies between where the vertex is and where it is wanted, so no pair comes nearer during the move than its
        // two sides have drifted at one end or the other.
        note_drift(drift_of(v, x));
        note_drift(drift_of(v, other_point(v)));
        note(LONGEST, finely(far));
        note(FURTHEST, u32(ceil(reach)));
    }
    hand_on(CONTROL_MOVE, lane);
}
