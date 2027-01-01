// Finds the pairs whose boxes are within the search distance of each other: every vertex against the triangles, and
// every edge of the cloth against the edges that come after it in the grid. The first of the two halves of the search,
// as the broad phase of the NeDO reference's `CountingEngine` (`nedo/collision/counting.py`): it reads little but boxes,
// and leaves measuring to pairs.wgsl.
//
// This is what both ways to look have in common: who looks, what it looks through and what it compares. The rest of the
// program has `look_for`, which lets some invocations of a workgroup look for one seeker: see seek_by_team.wgsl and seek.wgsl.
// SEEKERS seekers share a workgroup, since a GPU holds fewer small workgroups at once than it has room for.
@group(0) @binding(1) var<storage, read> positions: array<vec2<i32>>;
// After the last start, the largest extents: see grid_scan.wgsl.
@group(0) @binding(2) var<storage, read> starts: array<u32>;
// The boxes in the order of their cells: see grid_fill.wgsl.
@group(0) @binding(3) var<storage, read> ends: array<u32>;
@group(0) @binding(4) var<storage, read> sides: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> names: array<vec4<u32>>;
// Two numbers per pair found: the vertex and the place of the triangle in that order, or the places of the two edges.
// The pairs of edges lie behind the room for the others.
@group(0) @binding(6) var<storage, read_write> candidates: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> control: array<atomic<u32>>;

fn point(v: u32) -> Point {
    let first = positions[3u * v];
    let middle = positions[3u * v + 1u];
    let last = positions[3u * v + 2u];
    return Point(vec3<i32>(first, middle.x), bitcast<vec3<f32>>(vec3<i32>(middle.y, last)));
}

fn level(v: u32) -> u32 {
    let at = level_at(v);
    return u32(positions[at / 2u][at % 2u]);
}

// Who looks: its name in the pairs it finds, the count its pairs are numbered by, its vertices, twice the same for a
// vertex, whether it belongs to the cloth, its box in units, and the first place in the order of cells it looks at. Then
// what is_near compares: how far it looks in units, and where its box ends along each axis and how long it is once grown by that.
struct Seeker {
    name: u32,
    counted: u32,
    ends: vec2<u32>,
    is_cloth: bool,
    low: vec3<i32>,
    high: vec3<i32>,
    after: u32,
    reach: i32,
    top: vec3<u32>,
    around: vec3<u32>,
}

fn seeker_of(name: u32, counted: u32, ends: vec2<u32>, is_cloth: bool, low: vec3<i32>, high: vec3<i32>, after: u32) -> Seeker {
    let reach = i32(ceil(scene.query * UNITS)) + 1;
    return Seeker(
        name, counted, ends, is_cloth, low, high, after,
        reach, vec3<u32>(high + reach), min(vec3<u32>(high - low + 2 * reach), vec3<u32>(0xffffu)),
    );
}

// A grid to look through: its first cell, and for small primitives of the cloth, for the body's and for large ones how
// large they are at most and how wide their cells.
struct Grid {
    first_cell: u32,
    cloth: vec2<f32>,
    body: vec2<f32>,
    large: f32,
    large_width: f32,
}

// The cells of one size and part of a grid that a seeker looks through. Rows of cells along x lie one after the other in
// memory, so each row is one run of places, or two where the grid wraps around within it. The second ones are counted
// after all the first ones.
struct Rows {
    first_cell: u32,
    log: u32,
    low: vec3<i32>,
    across: vec3<u32>,
    first_x: u32,
    straight: u32,
    wrapped: u32,
    runs: u32,
}

fn rows_of(seeker: Seeker, first_cell: u32, log: u32, width: f32, extent: f32) -> Rows {
    let side = 1u << log;
    if (starts[first_cell + (1u << (3u * log))] <= max(starts[first_cell], seeker.after)) {
        return Rows();
    }
    // Middles lie up to half an extent beyond the search distance. A little more makes up for rounding.
    let reach = 1.0001 * (scene.query + 0.5 * extent) + 0.00002;
    let low = cell_of(UNIT * vec3<f32>(seeker.low) - vec3<f32>(reach), width);
    let across = min(vec3<u32>(cell_of(UNIT * vec3<f32>(seeker.high) + vec3<f32>(reach), width) - low + vec3<i32>(1)), vec3<u32>(side));
    let first_x = u32(low.x) & (side - 1u);
    let straight = min(first_x + across.x, side);
    let wrapped = first_x + across.x - straight;
    let runs = across.y * across.z * select(1u, 2u, wrapped > 0u);
    return Rows(first_cell, log, low, across, first_x, straight, wrapped, runs);
}

// The rows of one of the four groups of cells of a grid: small and then large ones, of each the cloth's and the body's.
fn rows_in(seeker: Seeker, grid: Grid, group: u32) -> Rows {
    let part = group % 2u;
    // Cloth looks at the body, never the body at itself, and cloth at cloth only when it collides with itself.
    if (part >= grid_parts() || (seeker.is_cloth && part == 0u && scene.self_contact == 0u) || (!seeker.is_cloth && part == 1u)) {
        return Rows();
    }
    let is_large = group >= 2u;
    let sizes = select(select(grid.cloth, grid.body, part == 1u), vec2<f32>(grid.large, grid.large_width), is_large);
    return rows_of(
        seeker, grid.first_cell + grid_part(is_large, part), select(scene.cells_log, LARGE_LOG, is_large),
        sizes.y, sizes.x,
    );
}

// The places in one run: the first, and the one after the last.
fn run_of(seeker: Seeker, rows: Rows, run: u32) -> vec2<u32> {
    let all = rows.across.y * rows.across.z;
    let second = run >= all;
    let row = run - select(0u, all, second);
    // The whole quotient: half a step on, rounding can not take it across. A GPU has no quick division of whole numbers.
    let up = u32((f32(row) + 0.5) / f32(rows.across.y));
    let base = rows.first_cell
        + bucket(vec3<i32>(0, rows.low.y + i32(row - up * rows.across.y), rows.low.z + i32(up)), rows.log);
    let first = max(starts[base + select(rows.first_x, 0u, second)], seeker.after);
    return vec2<u32>(first, max(first, starts[base + select(rows.straight, rows.wrapped, second)]));
}

fn write(seeker: Seeker, place: u32, name: u32, other: u32) {
    if (place < scene.candidate_room) {
        candidates[place + select(0u, scene.candidate_room, seeker.counted == CONTROL_EDGE_CANDIDATES)] = vec2<u32>(name, other);
    }
}

// How far apart two boxes lie along one axis, in units, but for what lies beyond the reach: that is any number above it. [top]
// and [around] are the seeker's, and [box] is the other's: see grid.wgsl.
fn gap(reach: i32, top: u32, around: u32, box: u32) -> i32 {
    let below = (top - box) & 0xffffu;
    let whole = around + (box >> 16u);
    // Negative when the grown box and the other do not meet. Two so long that they go all the way around always do.
    let within = min(i32(below), i32(whole) - i32(below)) | i32((whole >> 16u) << 15u);
    return max(reach - within, 0);
}

// Whether what is at one place in the order of cells is near the seeker, and none of its own.
fn is_near(seeker: Seeker, at: u32) -> bool {
    let x = gap(seeker.reach, seeker.top.x, seeker.around.x, ends[at]);
    if (x > seeker.reach) {
        return false;
    }
    let side = sides[at];
    let y = gap(seeker.reach, seeker.top.y, seeker.around.y, side.x);
    let z = gap(seeker.reach, seeker.top.z, seeker.around.z, side.y);
    if (max(y, z) > seeker.reach || x * x + y * y + z * z > seeker.reach * seeker.reach) {
        return false;
    }
    let corners = names[at];
    // An edge has no third corner, and its own number there means nothing.
    let third = select(corners.x, corners.z, at < scene.all_faces);
    return !(any(seeker.ends == corners.xx) || any(seeker.ends == corners.yy) || any(seeker.ends == vec2<u32>(third)));
}

// The seeker and the grid that vertex v looks through.
fn vertex_seeker(v: u32) -> Seeker {
    let there = min(v, scene.points - 1u);
    let x = point(there);
    let extra = vec3<i32>(extra_units(level(there)));
    return seeker_of(v, CONTROL_VERTEX_CANDIDATES, vec2<u32>(v), v < scene.cloth, units_below(x) - extra, units_above(x) + extra, 0u);
}

fn face_grid() -> Grid {
    return Grid(0u, face_sizes(0u), face_sizes(1u), f32(starts[2u * grid_cells() + 1u]) * UNIT, scene.large_face_cell);
}

// The same for the edge at a place in the order of cells. Edges look in that order, and only at those after them, so that
// each pair is found once. The body's come after all of the cloth's, so only the cloth's have to look.
fn edge_seeker(at: u32) -> Seeker {
    let edge = names[min(at, scene.all_faces + scene.edges - 1u)];
    let a = point(edge.x);
    let b = point(edge.y);
    let extra = vec3<i32>(extra_units(max(level(edge.x), level(edge.y))));
    return seeker_of(
        at, CONTROL_EDGE_CANDIDATES, edge.xy, true,
        min(units_below(a), units_below(b)) - extra, max(units_above(a), units_above(b)) + extra, at + 1u,
    );
}

fn edge_grid() -> Grid {
    return Grid(
        grid_cells(), edge_sizes(0u), edge_sizes(1u), f32(starts[2u * grid_cells() + 2u]) * UNIT, scene.large_edge_cell,
    );
}

// The first workgroups look for the vertices, and the others for the edges.
@compute @workgroup_size(64)
fn seek(@builtin(global_invocation_id) id: vec3<u32>, me: Lane) {
    let group = numbered(id) / 64u;
    let vertex_groups = (scene.points + SEEKERS - 1u) / SEEKERS;
    var seeker: Seeker;
    var grid: Grid;
    var is_there: bool;
    if (group < vertex_groups) {
        let v = group * SEEKERS + team_of(me);
        seeker = vertex_seeker(v);
        grid = face_grid();
        is_there = v < scene.points;
    } else {
        let edge = (group - vertex_groups) * SEEKERS + team_of(me);
        seeker = edge_seeker(scene.all_faces + edge);
        grid = edge_grid();
        is_there = edge < scene.edges;
    }
    look_for(seeker, is_there, grid, me);
}
