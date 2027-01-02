// Takes each vertex toward where it is wanted: the share of the way that the planes between it and its neighbours
// allow, and no further than its reach (room.wgsl) from where contacts were last searched. A vertex that is stopped at
// that reach, or has come to its edge, asks for a new search, which decide.wgsl grants. One stopped by a plane does not.
//
// The last step of Planar Divide and Truncate, as `Truncation.apply` on the processor: ported from
// `nedo/collision/dat.py` of the NeDO reference, which adapted it from Newton (Apache 2.0, see third-party/README.md).
@group(0) @binding(1) var<storage, read> wanted: array<i32>;
@group(0) @binding(2) var<storage, read_write> reference: array<i32>;
@group(0) @binding(3) var<storage, read_write> candidate: array<i32>;
// How far each cloth vertex was taken.
@group(0) @binding(4) var<storage, read_write> moved: array<f32>;
// See cells.wgsl. While number 1 is not zero, the last search failed.
@group(0) @binding(5) var<storage, read_write> control: array<atomic<u32>>;
// The bits of the share of its way each vertex may go, as divide.wgsl left them. Set back to all of it for the next
// move.
@group(0) @binding(6) var<storage, read_write> shares: array<u32>;
// Where the step's own velocity takes each cloth vertex, and where each of a body was to be when the step began (set_off.wgsl).
// Then where all were.
@group(0) @binding(7) var<storage, read> inertial: array<i32>;
@group(0) @binding(8) var<storage, read> origin: array<i32>;

// A vertex that has used up this share of its reach is searched for too where a search is for only a few. See few.wgsl.
const SPENT_SHARE: f32 = 0.75;
// A vertex this close to the edge of the reach, as a share of it, asks for a new search.
const EDGE_SHARE: f32 = 1e-6;
const SMALL: f32 = 1e-30;

// Number 1, read once for the workgroup: on Direct3D 12 Chrome makes an atomic read into a write, which all have to take turns at.
var<workgroup> full: u32;

fn goal(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(wanted[i], wanted[i + 1u], wanted[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(wanted[i + 3u], wanted[i + 4u], wanted[i + 5u])),
    );
}

fn searched(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(reference[i], reference[i + 1u], reference[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(reference[i + 3u], reference[i + 4u], reference[i + 5u])),
    );
}

fn point(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(candidate[i], candidate[i + 1u], candidate[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(candidate[i + 3u], candidate[i + 4u], candidate[i + 5u])),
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

fn put_candidate(v: u32, p: Point) {
    let i = 6u * v;
    let bits = bitcast<vec3<i32>>(p.rest);
    candidate[i] = p.cell.x;
    candidate[i + 1u] = p.cell.y;
    candidate[i + 2u] = p.cell.z;
    candidate[i + 3u] = bits.x;
    candidate[i + 4u] = bits.y;
    candidate[i + 5u] = bits.z;
}

// How many of a workgroup's vertices a search for only a few would be for, which one invocation hands on.
var<workgroup> few: atomic<u32>;

@compute @workgroup_size(64)
fn commit(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if (lane == 0u) {
        full = atomicLoad(&control[1]);
        atomicStore(&few, 0u);
    }
    let failed = workgroupUniformLoad(&full) != 0u;
    if (id.x < scene.points && take(id.x, failed)) {
        atomicAdd(&few, 1u);
    }
    workgroupBarrier();
    if (lane == 0u) {
        let all = atomicLoad(&few);
        if (all > 0u) {
            atomicAdd(&control[CONTROL_FEW], all);
        }
    }
}

// Takes one vertex along, and says whether a search for only a few would be for it.
fn take(v: u32, failed: bool) -> bool {
    if (v == 0u) {
        // What was known of the move is used up. See drift.wgsl. How many pairs were near it still counts: they may touch now.
        for (var number = 0u; number <= FURTHEST; number++) {
            atomicStore(&control[CONTROL_MOVE + number], 0u);
        }
    }
    let x = point(v);
    let o = way(searched(v), x);
    var d = way(x, goal(v));
    // A vertex of a body that has been held back too far heeds no cloth.
    if (v < scene.cloth || length(way(started(v), thrown(v))) <= LET_GO) {
        d *= bitcast<f32>(shares[v]);
    }
    shares[v] = bitcast<u32>(1.0);
    if (v >= scene.cloth) {
        // After a hard hit the body's vertices go together. See MOVES_OF_HIT.
        d *= min(1.0, scene.body_move / max(length(d), SMALL));
    }
    let noted = reference[level_at(v)];
    let reach = scene.reach + extra_room(level_in(noted));
    let a = dot(d, d);
    var budget = 1.0;
    if (a > 0.0 && length(o + d) > reach) {
        // Where the move leaves the sphere around the last search: the stable root of a quadratic.
        let b = 2.0 * dot(o, d);
        let c = dot(o, o) - reach * reach;
        let root = sqrt(max(b * b - 4.0 * a * c, 0.0));
        budget = clamp(select((-b + root) / max(2.0 * a, SMALL), -2.0 * c / max(b + root, SMALL), b >= 0.0), 0.0, 1.0);
    }
    // Where a search could not list every contact, nothing is known to be safe, and nothing moves: the step is
    // taken again once there is room, from everything as it was.
    if (failed) {
        return false;
    }
    let taken = d * budget;
    put_candidate(v, Point(x.cell, x.rest + taken));
    if (v < scene.cloth) {
        moved[3u * v] = taken.x;
        moved[3u * v + 1u] = taken.y;
        moved[3u * v + 2u] = taken.z;
    }
    let gone = length(o + taken);
    if (budget < 1.0 || gone >= reach * (1.0 - EDGE_SHARE)) {
        atomicAdd(&control[CONTROL_STOPPED], 1u);
        if (v < scene.cloth && length(way(started(v), thrown(v))) > scene.reach) {
            atomicOr(&control[CONTROL_STOPPED], STOPPED_FAST);
        }
    }
    let now = (noted & ~SPENT) | select(0, SPENT, budget < 1.0 || gone >= reach * SPENT_SHARE);
    if (now != noted) {
        reference[level_at(v)] = now;
    }
    return (now & (AGAIN | SPENT)) != 0;
}
