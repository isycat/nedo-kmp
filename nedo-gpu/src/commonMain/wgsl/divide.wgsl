// Planar Divide and Truncate: finds how far each vertex may go toward where it is wanted, so that no vertex passes
// through a triangle and no edge through an edge. Every pair of primitives that may meet (sift.wgsl) is divided by a
// plane between them, placed by how fast each side approaches, and each of its vertices may go at most a share gamma of
// the way to that plane. As `Truncation` on the processor.
//
// Ported from `nedo/collision/dat.py` of the NeDO reference, which adapted it from Newton
// (Copyright (c) 2025-2026 The Newton Developers, Apache 2.0; see third-party/README.md).
@group(0) @binding(1) var<storage, read> spots: array<vec4<i32>>;
@group(0) @binding(2) var<storage, read> moves: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> net: array<u32>;
@group(0) @binding(4) var<storage, read> control: array<u32>;
@group(0) @binding(5) var<storage, read> near_pairs: array<vec2<u32>>;
// For each vertex, the bits of the share of its way it may go: pairs lower it, and never raise it. The bits of
// floats that are not negative are in the order of the floats.
@group(0) @binding(6) var<storage, read_write> shares: array<atomic<u32>>;

// A dividing plane keeps at least this share of the gap on each side.
const LEAST_SHARE: f32 = 0.05;

// The four vertices of a pair: where each is, seen from the first, the move each is wanted to make, and the margin
// that is kept between the two primitives.
struct Four {
    ids: array<u32, 4>,
    at: array<vec3<f32>, 4>,
    going: array<vec3<f32>, 4>,
    margin: f32,
}

fn four(ids: array<u32, 4>) -> Four {
    var quad: Four;
    quad.ids = ids;
    let first = spots[ids[0]];
    var reach = 0.0;
    for (var k = 0u; k < 4u; k++) {
        let going = moves[ids[k]];
        quad.at[k] = between(first, spots[ids[k]]);
        quad.going[k] = going.xyz;
        reach = max(reach, going.w);
    }
    quad.margin = margin_at(reach);
    return quad;
}

// Limits the move of vertex k of the pair, which lies on the side of the plane through `plane` that `side` times
// the normal points to.
fn clip(quad: Four, k: u32, side: f32, normal: vec3<f32>, plane: vec3<f32>, margin: f32) {
    let height = side * dot(normal, quad.at[k] - plane) - margin;
    let after = height + side * dot(normal, quad.going[k]);
    var share = 1.0;
    if (height < 0.0) {
        // Already inside the margin: it may move away or along the plane, and not closer.
        share = select(0.0, 1.0, after >= height);
    } else if (after < 0.0) {
        share = clamp(height / (height - after) * scene.gamma, 0.0, 1.0);
    }
    if (share < 1.0) {
        atomicMin(&shares[quad.ids[k]], bitcast<u32>(share));
    }
}

// Divides the pair whose first primitive has `split` vertices by the plane `parting` found, and limits its vertices.
fn divide(quad: Four, split: u32, parting: Parting, margin: f32) {
    if (parting.gap <= 0.0) {
        return;
    }
    // How fast the first primitive comes down on the plane, and the second comes up to it.
    var closing = 0.0;
    var opening = 0.0;
    for (var k = 0u; k < 4u; k++) {
        let toward = dot(parting.normal, quad.going[k]);
        if (k < split) {
            closing = max(closing, -toward);
        } else {
            opening = max(opening, toward);
        }
    }
    // The plane lies nearer the side that approaches more slowly, and never closer than a twentieth of the gap, or
    // the margin, to either side.
    var ratio = 0.5;
    if (parting.gap >= 2.0 * margin) {
        if (closing + opening > 0.0) {
            ratio = opening / (closing + opening);
        }
        let least = max(LEAST_SHARE, margin / parting.gap);
        ratio = clamp(ratio, least, 1.0 - least);
    }
    let plane = parting.support + ratio * parting.gap * parting.normal;
    for (var k = 0u; k < 4u; k++) {
        clip(quad, k, select(-1.0, 1.0, k < split), parting.normal, plane, margin);
    }
}

fn divide_vertex_pair(pair: vec2<u32>) {
    let corners = net[NET_FACES] + 3u * (pair.y & ~PUSHES);
    let quad = four(array<u32, 4>(pair.x, net[corners], net[corners + 1u], net[corners + 2u]));
    divide(quad, 1u, part_vertex_triangle(quad.at[0], quad.at[1], quad.at[2], quad.at[3], quad.margin), quad.margin);
}

fn divide_edge_pair(pair: vec2<u32>) {
    let mine = net[NET_EDGES] + 2u * pair.x;
    let theirs = net[NET_EDGES] + 2u * (pair.y & ~PUSHES);
    let quad = four(array<u32, 4>(net[mine], net[mine + 1u], net[theirs], net[theirs + 1u]));
    divide(quad, 2u, part_edges(quad.at[0], quad.at[1], quad.at[2], quad.at[3], quad.margin), quad.margin);
}

@compute @workgroup_size(64)
fn divide_near(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let vertex_pairs = control[CONTROL_MOVE + NEAR_VERTEX_PAIRS];
    let edge_pairs = control[CONTROL_MOVE + NEAR_EDGE_PAIRS];
    let vertex_turns = (vertex_pairs + 63u) / 64u;
    let turns = vertex_turns + (edge_pairs + 63u) / 64u;
    for (var nth = 0u; nth < MANY; nth++) {
        let turn = id.x / 64u + nth * scene.striders;
        if (turn >= turns) {
            break;
        }
        if (turn < vertex_turns) {
            let at = 64u * turn + lane;
            if (at < vertex_pairs) {
                let pair = near_pairs[at];
                if ((pair.x & MAY_MEET) != 0u) {
                    divide_vertex_pair(vec2<u32>(pair.x & ~MAY_MEET, pair.y));
                }
            }
        } else {
            let at = 64u * (turn - vertex_turns) + lane;
            if (at < edge_pairs) {
                let pair = near_pairs[scene.pair_room + at];
                if ((pair.x & MAY_MEET) != 0u) {
                    divide_edge_pair(vec2<u32>(pair.x & ~MAY_MEET, pair.y));
                }
            }
        }
    }
}
