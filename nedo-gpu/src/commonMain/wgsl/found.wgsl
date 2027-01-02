// The single invocation that notes how much a search has found, and sets how many workgroups sort it. A list with no room
// for what was found makes the search fail, and nothing moves until room is made.
@group(0) @binding(1) var<storage, read_write> control: array<u32>;
@group(0) @binding(2) var<storage, read_write> counts: array<u32>;

// After the pairs within the search distance have been found: where each band of them goes in its list, and that nothing
// has moved since.
@compute @workgroup_size(1)
fn found() {
    let vertex_pairs = control[CONTROL_VERTEX_PAIRS];
    let edge_pairs = control[CONTROL_EDGE_PAIRS];
    // What a search for only a few found goes behind the bands of the last one for all: see few.wgsl.
    let is_few = control[CONTROL_IS_FEW] != 0u;
    let known = select(vec2<u32>(), vec2<u32>(control[CONTROL_ENDS + BANDS - 1u], control[CONTROL_ENDS + 2u * BANDS - 1u]), is_few);
    let has_room = max(vertex_pairs, edge_pairs) <= scene.pair_room;
    // When some pairs whose boxes are near had no room, the pairs the rest make are too few, and are counted again once
    // there is room.
    if (max(control[CONTROL_VERTEX_CANDIDATES], control[CONTROL_EDGE_CANDIDATES]) > scene.candidate_room) {
        control[CONTROL_FULL] |= 1u;
    }
    if (!has_room) {
        control[CONTROL_FULL] |= 2u;
    }
    control[CONTROL_WORK + 2u] += groups_of(64u, control[CONTROL_VERTEX_CANDIDATES]) + groups_of(64u, control[CONTROL_EDGE_CANDIDATES]);
    control[CONTROL_WORK + 3u] += groups_of(64u, vertex_pairs - known.x) + groups_of(64u, edge_pairs - known.y);
    let sorters = groups_of(PAIRS_A_GROUP, vertex_pairs - known.x) + groups_of(PAIRS_A_GROUP, edge_pairs - known.y);
    allow(OVER_PAIRS, select(0u, sorters, has_room));
    if (is_few) {
        return;
    }
    var end = 0u;
    for (var band = 0u; band < 2u * BANDS; band++) {
        if (band == BANDS) {
            end = 0u;
        }
        let start = end;
        end += control[CONTROL_TURNS + band];
        control[CONTROL_TURNS + band] = start;
        control[CONTROL_ENDS + band] = end;
    }
    for (var number = 0u; number < DRIFTS; number++) {
        control[CONTROL_TOUCH + number] = 0u;
        control[CONTROL_MOVE + number] = 0u;
    }
}
