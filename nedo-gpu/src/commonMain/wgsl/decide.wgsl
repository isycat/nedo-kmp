// Single invocations that decide what the GPU does next, so that nothing has to be read back in the middle of a step.
@group(0) @binding(1) var<storage, read_write> control: array<u32>;
// Three numbers of workgroups for each kind of pass the GPU decides about, as numbered below.
@group(0) @binding(2) var<storage, read_write> counts: array<u32>;
// The number of workgroups, one or none, of the single invocation that notes what a search found. It writes the
// numbers above, and a pass cannot write the buffer that says how often it runs.
@group(0) @binding(3) var<storage, read_write> gate: array<u32>;

// Asks for a search whatever the cloth did, as at the start of a time step.
@compute @workgroup_size(1)
fn demand() {
    control[CONTROL_SEARCH] = 1u;
}

// After a move that a vertex asked for a new search in.
@compute @workgroup_size(1)
fn decide() {
    decide_on(control[CONTROL_STOPPED] > 0u);
}

// After a proposal's move. The few vertices that a proposal throws beyond the reach of the last search wait there for the
// next step's, which is as safe, and most of them would have come back. Only when many are stopped is it worth a search, or
// when one is fast: it may have been thrown deep into the body, and must be free to come all the way back within the step.
@compute @workgroup_size(1)
fn decide_patiently() {
    decide_on(control[CONTROL_STOPPED] > scene.points / FEW);
}

// After the other proposals' moves.
@compute @workgroup_size(1)
fn decide_for_fast() {
    decide_on(control[CONTROL_STOPPED] >= STOPPED_FAST);
}

const FEW: u32 = 64u;

// When there is to be a search, the passes of the search get their workgroups, and otherwise none. Once a
// search has failed there are no more, until room has been made for what it found.
fn decide_on(is_asked: bool) {
    let any = (control[CONTROL_SEARCH] != 0u || is_asked) && control[CONTROL_FULL] == 0u;
    // One that the cloth did not ask for is for all: there may be no lists yet.
    let few = any && control[CONTROL_SEARCH] == 0u && scene.most_few > 0u && control[CONTROL_FEW] <= scene.most_few;
    control[CONTROL_SEARCH] = 0u;
    control[CONTROL_STOPPED] = 0u;
    if (any) {
        control[CONTROL_SEARCHES] += 1u;
        control[CONTROL_IS_FEW] = u32(few);
        control[CONTROL_VERTEX_PAIRS] = 0u;
        control[CONTROL_EDGE_PAIRS] = 0u;
        control[CONTROL_VERTEX_CANDIDATES] = 0u;
        control[CONTROL_EDGE_CANDIDATES] = 0u;
        control[CONTROL_FACE_EXTENT] = 0u;
        control[CONTROL_EDGE_EXTENT] = 0u;
        control[CONTROL_FEW_POINTS] = 0u;
        control[CONTROL_FEW_FACES] = 0u;
        control[CONTROL_FEW_EDGES] = 0u;
        for (var band = 0u; band < 2u * BANDS; band++) {
            control[CONTROL_TURNS + band] = 0u;
        }
    }
    var looking = groups_of(SEEKERS, scene.points) + groups_of(SEEKERS, (scene.edges + BESIDE - 1u) / BESIDE);
    if (few) {
        control[CONTROL_FEW_SEARCHES] += 1u;
        // What is found goes behind the pairs of the last search for all.
        control[CONTROL_VERTEX_PAIRS] = control[CONTROL_ENDS + BANDS - 1u];
        control[CONTROL_EDGE_PAIRS] = control[CONTROL_ENDS + 2u * BANDS - 1u];
        // About as many as they have vertices, triangles and edges. If they have more, the same workgroups take turns: see seekers.wgsl.
        looking = min(looking, groups_of(SEEKERS, 14u * control[CONTROL_FEW]) + 3u);
    }
    let cells = 2u * grid_cells();
    let primitives = scene.all_faces + scene.all_edges;
    allow(OVER_POINTS, select(0u, groups(scene.points), any));
    allow(OVER_PRIMITIVES, select(0u, groups(max(primitives, scene.points)), any));
    allow(OVER_CELLS, select(0u, groups_of(CELLS_A_GROUP, cells), any));
    allow(OVER_SEEKERS, select(0u, looking, any));
    allow(OVER_STRIDES, select(0u, scene.striders, any));
    if (!any) {
        allow(OVER_PAIRS, 0u);
    }
    gate[0] = select(0u, 1u, any);
    gate[1] = 1u;
    gate[2] = 1u;
}
