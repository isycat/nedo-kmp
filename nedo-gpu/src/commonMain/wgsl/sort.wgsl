// Writes the pairs a search found to their lists, band after band (bands.wgsl), as `_scatter_bucketed` of the NeDO
// reference. A workgroup counts its pairs of each band, takes all their places at once, and puts its pairs in order
// before it writes them, so that invocations next to each other write next to each other. The first workgroups sort the
// pairs of a vertex and a triangle, and the others the pairs of edges.
@group(0) @binding(1) var<storage, read> found: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> vertex_pairs: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> edge_pairs: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> control: array<atomic<u32>>;

const SORTERS: u32 = 256u;
// How many of the list a workgroup sorts there are.
var<workgroup> listed: u32;
var<workgroup> tallies: array<atomic<u32>, BANDS>;
// Where each band starts among the workgroup's pairs, and what to add there to have the place in the whole list.
var<workgroup> firsts: array<u32, BANDS>;
var<workgroup> shifts: array<u32, BANDS>;
var<workgroup> ordered: array<vec2<u32>, SORTERS>;

fn band_in(pair: vec2<u32>) -> u32 {
    return (pair.y >> BAND_SHIFT) % BANDS;
}

@compute @workgroup_size(SORTERS)
fn sort(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let group = id.y * ROW + id.x;
    let vertex_groups = (min(atomicLoad(&control[CONTROL_VERTEX_PAIRS]), scene.pair_room) + SORTERS - 1u) / SORTERS;
    let are_edges = group >= vertex_groups;
    let at = (group - select(0u, vertex_groups, are_edges)) * SORTERS + lane;
    let turns = CONTROL_TURNS + select(0u, BANDS, are_edges);
    if (lane == 0u) {
        listed = min(atomicLoad(&control[select(CONTROL_VERTEX_PAIRS, CONTROL_EDGE_PAIRS, are_edges)]), scene.pair_room);
    }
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
        let pair_there = vec2<u32>(mine.x, mine.y & ~((BANDS - 1u) << BAND_SHIFT));
        if (are_edges) {
            edge_pairs[place] = pair_there;
        } else {
            vertex_pairs[place] = pair_there;
        }
    }
}
