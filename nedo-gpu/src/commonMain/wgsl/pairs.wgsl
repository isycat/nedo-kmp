// Measures the pairs whose boxes are near each other (seek.wgsl) and lists those within the search distance: vertices
// and triangles, and pairs of edges. The same pairs as `ContactDetector` lists on the processor.
//
// Pairs of two body primitives are never listed. Pairs of two cloth primitives are left out when they share a vertex,
// or a seam joins them, and are marked as not pushing when they are neighbours in the mesh: neighbours must not
// cross, but pushing them apart would crumple the cloth.
//
// Whoever finds pairs takes places for them at the end of the list, which sort.wgsl then puts in order. A pair is two
// numbers: the vertex and the triangle, or the two edges, the lower number first, with the bit PUSHES set in the second
// when the pair pushes apart, and its band of distance (bands.wgsl) below that. A list with no room for them all still
// counts them. The pairs of edges, and the candidates for them, lie behind the room for the others.
@group(0) @binding(1) var<storage, read> spots: array<vec4<i32>>;
@group(0) @binding(2) var<storage, read> net: array<u32>;
@group(0) @binding(3) var<storage, read> names: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> candidates: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> found: array<vec2<u32>>;
// How many pairs each list has so far, among other numbers.
@group(0) @binding(6) var<storage, read_write> control: array<atomic<u32>>;

fn vertex_pair(candidate: vec2<u32>) -> vec2<u32> {
    return measured(candidate.x, names[candidate.y]);
}

fn edge_pair(candidate: vec2<u32>) -> vec2<u32> {
    return measured_edges(names[candidate.x], names[candidate.y]);
}

// How many pairs with boxes near each other to measure, and the number of the workgroup.
var<workgroup> plan: vec2<u32>;
// How many pairs a workgroup found in each band.
var<workgroup> tallies: array<atomic<u32>, BANDS>;

// Measures a workgroup's share of the candidates, 64 at a time and one lot after the other, so that vertices next to each
// other are read together. A workgroup counts the bands of all it found and adds them to the others' once.
fn measure_all(are_edges: bool, listed: u32, counted: u32, turns: u32, me: Lane) {
    if (me.index == 0u) {
        plan.x = min(atomicLoad(&control[listed]), scene.candidate_room);
    }
    if (me.index < BANDS) {
        atomicStore(&tallies[me.index], 0u);
    }
    let taken = workgroupUniformLoad(&plan);
    let near_from = select(0u, scene.candidate_room, are_edges);
    let found_from = select(0u, scene.pair_room, are_edges);
    let lots = (taken.x + 63u) / 64u;
    let share = (lots + scene.striders - 1u) / scene.striders;
    let end = min((taken.y + 1u) * share, lots);
    for (var nth = 0u; nth < MANY; nth++) {
        let lot = taken.y * share + nth;
        if (lot >= end) {
            break;
        }
        let at = 64u * lot + me.index;
        var pair = NONE;
        if (at < taken.x) {
            if (are_edges) {
                pair = edge_pair(candidates[near_from + at]);
            } else {
                pair = vertex_pair(candidates[near_from + at]);
            }
        }
        let is_pair = pair.x != NONE.x;
        let place = take_place(is_pair, counted, me);
        if (is_pair) {
            atomicAdd(&tallies[(pair.y >> BAND_SHIFT) % BANDS], 1u);
            if (place < scene.pair_room) {
                found[found_from + place] = pair;
            }
        }
    }
    workgroupBarrier();
    if (me.index < BANDS) {
        let count = atomicLoad(&tallies[me.index]);
        if (count > 0u) {
            atomicAdd(&control[turns + me.index], count);
        }
    }
}

@compute @workgroup_size(64)
fn measure(@builtin(workgroup_id) group: vec3<u32>, me: Lane) {
    if (me.index == 0u) {
        plan.y = group.x;
    }
    measure_all(false, CONTROL_VERTEX_CANDIDATES, CONTROL_VERTEX_PAIRS, CONTROL_TURNS, me);
    workgroupBarrier();
    measure_all(true, CONTROL_EDGE_CANDIDATES, CONTROL_EDGE_PAIRS, CONTROL_TURNS + BANDS, me);
}
