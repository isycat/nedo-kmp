// Writes the pairs a search found to their lists, band after band (bands.wgsl), as `_scatter_bucketed` of the NeDO
// reference. A workgroup counts its pairs of each band, takes all their places at once, and puts its pairs in order
// before it writes them, so that invocations next to each other write next to each other. The first workgroups sort the
// pairs of a vertex and a triangle, and the others the pairs of edges.
@group(0) @binding(1) var<storage, read> found: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> vertex_pairs: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> edge_pairs: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> control: array<atomic<u32>>;

const SORTERS: u32 = 256u;
// How many of each list there are, how many of them lie in the bands already, and whether the search was for only a few: what it found goes
// behind the bands as it is.
struct Plan {
    listed: vec2<u32>,
    known: vec2<u32>,
    is_few: u32,
}
var<workgroup> plan: Plan;
var<workgroup> tallies: array<atomic<u32>, BANDS>;
// Where each band starts among the workgroup's pairs, and what to add there to have the place in the whole list.
var<workgroup> firsts: array<u32, BANDS>;
var<workgroup> shifts: array<u32, BANDS>;
var<workgroup> ordered: array<vec2<u32>, SORTERS>;

fn band_in(pair: vec2<u32>) -> u32 {
    return (pair.y >> BAND_SHIFT) % BANDS;
}

fn put(are_edges: bool, place: u32, pair: vec2<u32>) {
    let without_band = vec2<u32>(pair.x, pair.y & ~((BANDS - 1u) << BAND_SHIFT));
    if (are_edges) {
        edge_pairs[place] = without_band;
    } else {
        vertex_pairs[place] = without_band;
    }
}

@compute @workgroup_size(SORTERS)
fn sort(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let group = id.y * ROW + id.x;
    if (lane == 0u) {
        plan.listed = min(
            vec2<u32>(atomicLoad(&control[CONTROL_VERTEX_PAIRS]), atomicLoad(&control[CONTROL_EDGE_PAIRS])), vec2<u32>(scene.pair_room),
        );
        plan.is_few = atomicLoad(&control[CONTROL_IS_FEW]);
        plan.known = vec2<u32>();
        if (plan.is_few != 0u) {
            plan.known = vec2<u32>(atomicLoad(&control[CONTROL_ENDS + BANDS - 1u]), atomicLoad(&control[CONTROL_ENDS + 2u * BANDS - 1u]));
        }
    }
    let taken = workgroupUniformLoad(&plan);
    let vertex_groups = (taken.listed.x - taken.known.x + SORTERS - 1u) / SORTERS;
    let are_edges = group >= vertex_groups;
    let at = select(taken.known.x, taken.known.y, are_edges) + (group - select(0u, vertex_groups, are_edges)) * SORTERS + lane;
    let listed = select(taken.listed.x, taken.listed.y, are_edges);
    if (taken.is_few != 0u) {
        if (at < listed) {
            put(are_edges, at, found[at + select(0u, scene.pair_room, are_edges)]);
        }
        return;
    }
    let turns = CONTROL_TURNS + select(0u, BANDS, are_edges);
    if (lane < BANDS) {
        atomicStore(&tallies[lane], 0u);
    }
    workgroupBarrier();
    let is_there = at < listed;
    var pair = vec2<u32>();
    var turn = 0u;
    if (is_there) {
        pair = found[at + select(0u, scene.pair_room, are_edges)];
        turn = atomicAdd(&tallies[band_in(pair)], 1u);
    }
    workgroupBarrier();
    if (lane < BANDS) {
        let count = atomicLoad(&tallies[lane]);
        var first = 0u;
        for (var band = 0u; band < lane; band++) {
            first += atomicLoad(&tallies[band]);
        }
        firsts[lane] = first;
        if (count > 0u) {
            shifts[lane] = atomicAdd(&control[turns + lane], count) - first;
        }
    }
    workgroupBarrier();
    if (is_there) {
        ordered[firsts[band_in(pair)] + turn] = pair;
    }
    workgroupBarrier();
    // The pairs of a workgroup are the first of its places, in order or not.
    if (is_there) {
        let mine = ordered[lane];
        let place = shifts[band_in(mine)] + lane;
        put(are_edges, place, mine);
    }
}
