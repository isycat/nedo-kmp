// Sorts the triangles and the edges of the whole mesh into two grids (cells.wgsl): first each primitive's box, its
// cell and its turn within that cell are worked out, then, once the counts of the cells have been added up into where
// each one starts, each primitive is written to its place, with all that a search needs of it, so that primitives near
// each other in space are near each other in memory.
//
// Counting also packs where every vertex is for the pairs to be measured by (spots.wgsl).
@group(0) @binding(1) var<storage, read> positions: array<i32>;
@group(0) @binding(2) var<storage, read> net: array<u32>;
// Five numbers per primitive: its box along x, y and z, start and length in 16 bits each, its cell and its turn there. Then, for a search
// for only a few, a triangle of every vertex, and the vertices, the triangles and the edges that it is for: see few.wgsl.
@group(0) @binding(3) var<storage, read_write> boxes: array<u32>;
// How many primitives lie in each cell. Zero between searches.
@group(0) @binding(4) var<storage, read_write> tally: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> control: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> spots: array<vec4<i32>>;

fn point(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(positions[i], positions[i + 1u], positions[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(positions[i + 3u], positions[i + 4u], positions[i + 5u])),
    );
}

fn level(v: u32) -> u32 {
    return level_in(positions[level_at(v)]);
}

// Notes the box of primitive p and takes a place in its cell.
fn place(p: u32, low: vec3<i32>, high: vec3<i32>) {
    let is_edge = p >= scene.all_faces;
    let across = high - low;
    let extent = max(across.x, max(across.y, across.z));
    let part = select(u32(p >= scene.faces), u32(p - scene.all_faces >= scene.edges), is_edge);
    let sizes = select(face_sizes(part), edge_sizes(part), is_edge);
    let large = f32(extent) * UNIT > sizes.x;
    var width = sizes.y;
    if (large) {
        width = select(scene.large_face_cell, scene.large_edge_cell, is_edge);
        atomicMax(&control[select(CONTROL_FACE_EXTENT, CONTROL_EDGE_EXTENT, is_edge)], u32(extent));
    }
    let middle = 0.5 * UNIT * vec3<f32>(low + high);
    let cell = select(0u, grid_cells(), is_edge) + grid_part(large, part)
        + bucket(cell_of(middle, width), select(scene.cells_log, LARGE_LOG, large));
    boxes[5u * p] = packed_ends(low.x, high.x);
    boxes[5u * p + 1u] = packed_ends(low.y, high.y);
    boxes[5u * p + 2u] = packed_ends(low.z, high.z);
    boxes[5u * p + 3u] = cell;
    boxes[5u * p + 4u] = atomicAdd(&tally[cell], 1u);
}

var<workgroup> for_few: u32;

// Lists one of the few that the search is for, if this vertex or this corner of it is.
fn list(kind: u32, name: u32, noted: i32) {
    if (for_few != 0u && (noted & AGAIN) != 0) {
        boxes[few_at(kind) + atomicAdd(&control[CONTROL_FEW_POINTS + kind], 1u)] = name;
    }
}

fn noted(v: u32) -> i32 {
    return positions[level_at(v)];
}

@compute @workgroup_size(64)
fn grid_count(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if (lane == 0u) {
        for_few = atomicLoad(&control[CONTROL_IS_FEW]);
    }
    workgroupBarrier();
    let p = numbered(id);
    if (p < scene.points) {
        spots[p] = levelled(spot_of(point(p)), level(p));
        list(0u, p, noted(p));
    }
    if (p < scene.all_faces) {
        let corners = net[NET_FACES] + 3u * p;
        let a = point(net[corners]);
        let b = point(net[corners + 1u]);
        let c = point(net[corners + 2u]);
        let extra = extra_units(max(level(net[corners]), max(level(net[corners + 1u]), level(net[corners + 2u]))));
        place(
            p, min(units_below(a), min(units_below(b), units_below(c))) - vec3<i32>(extra),
            max(units_above(a), max(units_above(b), units_above(c))) + vec3<i32>(extra),
        );
        list(1u, p, noted(net[corners]) | noted(net[corners + 1u]) | noted(net[corners + 2u]));
    } else if (p < scene.all_faces + scene.all_edges) {
        let at = net[NET_EDGES] + 2u * (p - scene.all_faces);
        let a = point(net[at]);
        let b = point(net[at + 1u]);
        let extra = vec3<i32>(extra_units(max(level(net[at]), level(net[at + 1u]))));
        place(p, min(units_below(a), units_below(b)) - extra, max(units_above(a), units_above(b)) + extra);
        list(2u, p, noted(net[at]) | noted(net[at + 1u]));
    }
}
