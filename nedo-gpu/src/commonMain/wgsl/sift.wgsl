// Lists the few pairs that can matter out of all that the last search found: those that may touch, or those that may meet
// during a move. As `_pair_filter` and `cross_contact_filter` of the NeDO reference (`nedo/collision/dat.py`, which it
// adapted from Newton, and `nedo/energy/kernels.py`; both Apache 2.0, see third-party/README.md).
//
// The lists are in bands of how far apart the pairs were (bands.wgsl). No pair has come nearer than its two sides have
// drifted since, so the bands past what matters now are not looked at. Of the rest only boxes are compared, which
// lay.wgsl and wrap.wgsl have made.
//
// Where TOUCHING_TOO, those sifted for a move are also all that may touch once it is made, so that nothing is sifted anew
// then. A vertex ends up inside the box its move was given, so two sides that then touch had boxes no further apart than
// the distance they touch within.
@group(0) @binding(1) var<storage, read> bounds: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> vertex_pairs: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> edge_pairs: array<vec2<u32>>;
// First the pairs of a vertex and a triangle, and from `scene.pair_room` on those of edges.
@group(0) @binding(4) var<storage, read_write> near_pairs: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> control: array<atomic<u32>>;

// How many pairs of each list to look at, and the number of the workgroup.
var<workgroup> plan: vec3<u32>;

// How far two vertices may have come nearer to each other since the last search, m.
fn drifted(slots: u32) -> f32 {
    var across = vec3<f32>();
    for (var axis = 0u; axis < 3u; axis++) {
        across[axis] = f32(atomicLoad(&control[slots + 1u + axis])) + f32(atomicLoad(&control[slots + 4u + axis]));
    }
    return 1.000001 * min(2.0 * f32(atomicLoad(&control[slots])), length(across)) / FINE;
}

// How many pairs of each list were no further apart than this.
fn within(distance: f32) -> vec2<u32> {
    let band = last_band(distance);
    return vec2<u32>(atomicLoad(&control[CONTROL_ENDS + band]), atomicLoad(&control[CONTROL_ENDS + BANDS + band]));
}

// Whether two boxes come within `beyond` steps of each other along one axis, given both ends of each.
fn meet_along(a: u32, b: u32, beyond: u32) -> bool {
    let widths = (((a >> 16u) - a) & 0xffffu) + (((b >> 16u) - b) & 0xffffu);
    return (((a >> 16u) + beyond - b) & 0xffffu) <= widths + 2u * beyond;
}

fn meet(a: vec4<u32>, b: vec4<u32>, beyond: u32) -> bool {
    return meet_along(a.x, b.x, beyond) && meet_along(a.y, b.y, beyond) && meet_along(a.z, b.z, beyond);
}

// Whether a pair with these boxes matters, and what is noted of it. It does if they meet and either side moves, and where
// `also_near`, if it pushes apart and they come within `beyond` steps of each other.
struct Sifted {
    is_near: bool,
    noted: u32,
}

fn sifted(pair: vec2<u32>, a: vec4<u32>, b: vec4<u32>, marked: u32, beyond: u32) -> Sifted {
    if (TOUCHING_TOO && marked == 0u) {
        let does_push = (pair.y & PUSHES) != 0u;
        if (!meet(a, b, select(0u, beyond, does_push))) {
            return Sifted(false, 0u);
        }
        let may_meet = (a.w | b.w) != 0u && meet(a, b, 0u);
        return Sifted(may_meet || does_push, select(0u, MAY_MEET, may_meet));
    }
    return Sifted((pair.y & marked) == marked && (a.w | b.w) != 0u && meet(a, b, 0u), MAY_MEET);
}

// Goes through the pairs, 64 at a time, in turns with the other workgroups. See team.wgsl for how places are taken.
fn sift(slots: u32, marked: u32, me: Lane) {
    // Boxes are rounded outward to whole steps, and spots to far less than this.
    let beyond = u32(coarsely(1.001 * touch_radius() + 2e-6));
    let taken = workgroupUniformLoad(&plan);
    let vertex_turns = (taken.x + 63u) / 64u;
    let turns = vertex_turns + (taken.y + 63u) / 64u;
    if (taken.z == 0u && me.index == 0u) {
        atomicAdd(&control[CONTROL_WORK + select(0u, 1u, slots == CONTROL_MOVE)], turns);
    }
    for (var nth = 0u; nth < MANY; nth++) {
        let turn = taken.z + nth * scene.striders;
        if (turn >= turns) {
            break;
        }
        let are_edges = turn >= vertex_turns;
        var pair = vec2<u32>();
        var found = Sifted(false, 0u);
        if (are_edges) {
            let at = 64u * (turn - vertex_turns) + me.index;
            if (at < taken.y) {
                pair = edge_pairs[at];
                let edges = scene.points + scene.all_faces;
                found = sifted(pair, bounds[edges + pair.x], bounds[edges + (pair.y & ~PUSHES)], marked, beyond);
            }
        } else {
            let at = 64u * turn + me.index;
            if (at < taken.x) {
                pair = vertex_pairs[at];
                found = sifted(pair, bounds[pair.x], bounds[scene.points + (pair.y & ~PUSHES)], marked, beyond);
            }
        }
        let counted = slots + select(NEAR_VERTEX_PAIRS, NEAR_EDGE_PAIRS, are_edges);
        let place = select(0u, scene.pair_room, are_edges) + take_place(found.is_near, counted, me);
        if (found.is_near) {
            near_pairs[place] = vec2<u32>(pair.x | found.noted, pair.y);
        }
    }
}

// The pairs that push apart and may be within their contact distance.
@compute @workgroup_size(64)
fn sift_touch(@builtin(global_invocation_id) id: vec3<u32>, me: Lane) {
    if (me.index == 0u) {
        plan = vec3<u32>(0u, 0u, id.x / 64u);
        if (atomicLoad(&control[CONTROL_FULL]) == 0u) {
            plan = vec3<u32>(within((touch_radius() + drifted(CONTROL_TOUCH)) * 1.001 + 0.00006), id.x / 64u);
        }
    }
    sift(CONTROL_TOUCH, PUSHES, me);
}

// The pairs that may meet while every vertex goes where it is wanted, and where TOUCHING_TOO those that may touch then.
@compute @workgroup_size(64)
fn sift_move(@builtin(global_invocation_id) id: vec3<u32>, me: Lane) {
    if (me.index == 0u) {
        plan = vec3<u32>(0u, 0u, id.x / 64u);
        let longest = atomicLoad(&control[CONTROL_MOVE + LONGEST]);
        // A move as long as FINE can say may be any longer.
        let is_known = longest < u32(FINE);
        if ((longest > 0u || TOUCHING_TOO) && atomicLoad(&control[CONTROL_FULL]) == 0u) {
            let reach = f32(atomicLoad(&control[CONTROL_MOVE + FURTHEST]));
            let nearer = drifted(CONTROL_MOVE) + 2.0 * f32(longest) / FINE;
            var meets = nearer * 1.001 + 68.0 * margin_at(reach) + BOX_REACH * reach;
            if (TOUCHING_TOO) {
                meets = max(meets, (touch_radius() + nearer) * 1.001 + 0.00006);
            }
            plan = vec3<u32>(within(select(scene.query, meets, is_known)), id.x / 64u);
        }
    }
    sift(CONTROL_MOVE, 0u, me);
}
