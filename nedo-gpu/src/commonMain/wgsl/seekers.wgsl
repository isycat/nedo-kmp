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
// See grid.wgsl.
@group(0) @binding(8) var<storage, read> boxes: array<u32>;

fn point(v: u32) -> Point {
    let first = positions[3u * v];
    let middle = positions[3u * v + 1u];
    let last = positions[3u * v + 2u];
    return Point(vec3<i32>(first, middle.x), bitcast<vec3<f32>>(vec3<i32>(middle.y, last)));
}

fn level(v: u32) -> u32 {
    let at = level_at(v);
    return level_in(positions[at / 2u][at % 2u]);
}

// What a seeker of a search for only a few is, or NOT_FEW in one for all.
const NOT_FEW: u32 = 3u;

// How many edges may lie across, in cells, and still look together.
const NEAR_CELLS: f32 = 4.0;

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
    kind: u32,
}

fn seeker_of(name: u32, counted: u32, ends: vec2<u32>, is_cloth: bool, low: vec3<i32>, high: vec3<i32>, after: u32) -> Seeker {
    let reach = i32(ceil(scene.query * UNITS)) + 1;
    return Seeker(
        name, counted, ends, is_cloth, low, high, after,
        reach, vec3<u32>(high + reach), min(vec3<u32>(high - low + 2 * reach), vec3<u32>(0xffffu)), NOT_FEW,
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
        // A triangle has found a vertex, and of two edges the one that comes first is named first.
        let is_turned = seeker.kind == 1u || (seeker.kind == 2u && other < name);
        candidates[place + select(0u, scene.candidate_room, seeker.counted == CONTROL_EDGE_CANDIDATES)] =
            select(vec2<u32>(name, other), vec2<u32>(other, name), is_turned);
    }
}

// Edges next to each other in the order of cells are near each other in space too, and would look through nearly the same cells. So
// BESIDE of them look together, as one seeker around them all. What is near that is compared with the box of each, which needs no more reading.
// Where such edges are far from each other after all, as where one row of cells ends and the next one starts, each looks alone.
//
// The places of a seeker that is more than one, and how many of its first ones are there: 1 for any other.
struct Box {
    top: vec3<u32>,
    around: vec3<u32>,
    ends: vec2<u32>,
}

var<private> first_box: Box;
var<private> second_box: Box;
var<private> third_box: Box;
var<private> fourth_box: Box;
var<private> beside: u32;

fn box_of(seeker: Seeker) -> Box {
    return Box(seeker.top, seeker.around, seeker.ends);
}

fn is_near_box(reach: i32, box: Box, x_side: u32, side: vec2<u32>, corners: vec2<u32>) -> bool {
    let x = gap(reach, box.top.x, box.around.x, x_side);
    let y = gap(reach, box.top.y, box.around.y, side.x);
    let z = gap(reach, box.top.z, box.around.z, side.y);
    return max(x, max(y, z)) <= reach && x * x + y * y + z * z <= reach * reach
        && !(any(box.ends == corners) || any(box.ends == corners.yx));
}

// Which of the seeker's are near what is at one place, a bit for each. For one alone that is its first.
fn near_ones(seeker: Seeker, at: u32) -> u32 {
    if (beside == 1u) {
        return u32(is_near(seeker, at));
    }
    let x_side = ends[at];
    if (gap(seeker.reach, seeker.top.x, seeker.around.x, x_side) > seeker.reach) {
        return 0u;
    }
    let side = sides[at];
    if (max(gap(seeker.reach, seeker.top.y, seeker.around.y, side.x), gap(seeker.reach, seeker.top.z, seeker.around.z, side.y)) > seeker.reach) {
        return 0u;
    }
    let corners = names[at].xy;
    // Each pair is found by the one of its edges that comes first, and that goes among the seeker's own too.
    let after = at - seeker.name;
    let there = ((1u << min(after, beside)) - 1u);
    return there & (u32(is_near_box(seeker.reach, first_box, x_side, side, corners))
        | (u32(is_near_box(seeker.reach, second_box, x_side, side, corners)) << 1u)
        | (u32(is_near_box(seeker.reach, third_box, x_side, side, corners)) << 2u)
        | (u32(is_near_box(seeker.reach, fourth_box, x_side, side, corners)) << 3u));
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
    let edge = names[min(at, scene.all_faces + scene.all_edges - 1u)];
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

// The place of a primitive in the order of cells.
fn place_of(p: u32) -> u32 {
    return starts[boxes[5u * p + 3u]] + boxes[5u * p + 4u];
}

// The seeker for a triangle of the few, which looks for triangles, to find their vertices.
fn face_seeker(at: u32) -> Seeker {
    let face = names[at];
    let a = point(face.x);
    let b = point(face.y);
    let c = point(face.z);
    let extra = vec3<i32>(extra_units(max(level(face.x), max(level(face.y), level(face.z)))));
    return seeker_of(
        at, CONTROL_VERTEX_CANDIDATES, vec2<u32>(NOTHING), face.w < scene.faces,
        min(units_below(a), min(units_below(b), units_below(c))) - extra,
        max(units_above(a), max(units_above(b), units_above(c))) + extra, 0u,
    );
}

const NOTHING: u32 = 0xffffffffu;

fn is_few(v: u32) -> bool {
    let at = level_at(v);
    return (positions[at / 2u][at % 2u] & AGAIN) != 0;
}

// What a seeker of a search for only a few takes from a place that is near it, or NOTHING three times: nothing that whoever lies there finds too.
// For a triangle it is the vertices there that the search is not for, each by one of its triangles alone.
fn taken(seeker: Seeker, at: u32) -> vec3<u32> {
    let other = names[at];
    if (seeker.kind == 2u) {
        let finds_me = is_few(other.x) || is_few(other.y);
        return vec3<u32>(select(at, NOTHING, at == seeker.name || (finds_me && at < seeker.name)), NOTHING, NOTHING);
    }
    if (seeker.kind == 0u) {
        return vec3<u32>(at, NOTHING, NOTHING);
    }
    let mine = names[seeker.name].xyz;
    var all = other.xyz;
    for (var corner = 0u; corner < 3u; corner++) {
        let v = all[corner];
        if (boxes[few_at(0u) - scene.points + v] != other.w || is_few(v) || any(mine == vec3<u32>(v))) {
            all[corner] = NOTHING;
        }
    }
    return all;
}

var<workgroup> looked_for: vec4<u32>;
// The number of the workgroup, which browsers only then take to be the same for all its lanes, as a barrier needs.
var<workgroup> looking_as: u32;

// Looks for what is near the few that a search is for: their vertices, then their triangles, and then their edges, of which a workgroup
// has only one kind.
fn seek_few(number_of_group: u32, me: Lane) {
    if (me.index == 0u) {
        let all = vec3<u32>(
            atomicLoad(&control[CONTROL_FEW_POINTS]), atomicLoad(&control[CONTROL_FEW_FACES]), atomicLoad(&control[CONTROL_FEW_EDGES]),
        );
        looking_as = number_of_group;
        looked_for = vec4<u32>(all, min(groups_looking(), groups_of_seekers(14u * atomicLoad(&control[CONTROL_FEW])) + 3u));
    }
    beside = 1u;
    let all = workgroupUniformLoad(&looked_for);
    let group = workgroupUniformLoad(&looking_as);
    if (group >= all.w) {
        return;
    }
    let first_faces = groups_of_seekers(all.x);
    let first_edges = first_faces + groups_of_seekers(all.y);
    let end = first_edges + groups_of_seekers(all.z);
    for (var nth = 0u; nth < MANY; nth++) {
        let turn = group + nth * all.w;
        if (turn >= end) {
            break;
        }
        let kind = u32(turn >= first_faces) + u32(turn >= first_edges);
        let number = (turn - select(0u, select(first_faces, first_edges, kind == 2u), kind > 0u)) * SEEKERS + team_of(me);
        let is_there = number < all[kind];
        let name = boxes[few_at(kind) + min(number, all[kind] - 1u)];
        var seeker: Seeker;
        var grid = face_grid();
        if (kind == 0u) {
            seeker = vertex_seeker(name);
        } else if (kind == 1u) {
            seeker = face_seeker(place_of(name));
        } else {
            seeker = edge_seeker(place_of(name));
            seeker.is_cloth = name - scene.all_faces < scene.edges;
            seeker.after = 0u;
            grid = edge_grid();
        }
        seeker.kind = kind;
        look_for(seeker, is_there, grid, me);
    }
}

fn groups_of_seekers(count: u32) -> u32 {
    return (count + SEEKERS - 1u) / SEEKERS;
}

// How many workgroups a search for all has.
fn groups_looking() -> u32 {
    return groups_of_seekers(scene.points) + groups_of_seekers((scene.edges + BESIDE - 1u) / BESIDE);
}

// Looks for what is near the edges from one place on, which are together when they are near each other.
fn seek_edges(first: u32, me: Lane) {
    let end = scene.all_faces + scene.edges;
    let is_there = first < end;
    let count = min(BESIDE, max(end, first + 1u) - first);
    let a = edge_seeker(first);
    let b = edge_seeker(min(first + 1u, end - 1u));
    let c = edge_seeker(min(first + 2u, end - 1u));
    let d = edge_seeker(min(first + 3u, end - 1u));
    let low = min(min(a.low, b.low), min(c.low, d.low));
    let high = max(max(a.high, b.high), max(c.high, d.high));
    let across = high - low;
    let apart = f32(max(across.x, max(across.y, across.z))) * UNIT > NEAR_CELLS * scene.edge_cell;
    let grid = edge_grid();
    if (!agreed(apart && is_there, me)) {
        var all = seeker_of(first, CONTROL_EDGE_CANDIDATES, vec2<u32>(NOTHING), true, low, high, first + 1u);
        first_box = box_of(a);
        second_box = box_of(b);
        third_box = box_of(c);
        fourth_box = box_of(d);
        beside = count;
        if (count == 1u) {
            all = a;
        }
        look_for(all, is_there, grid, me);
        return;
    }
    beside = 1u;
    for (var nth = 0u; nth < BESIDE; nth++) {
        look_for(edge_seeker(min(first + nth, end - 1u)), first + nth < end, grid, me);
    }
}

// The first workgroups look for the vertices, and the others for the edges.
@compute @workgroup_size(64)
fn seek(@builtin(global_invocation_id) id: vec3<u32>, me: Lane) {
    let group = numbered(id) / 64u;
    if (starts[2u * grid_cells() + 3u] != 0u) {
        seek_few(group, me);
        return;
    }
    let vertex_groups = groups_of_seekers(scene.points);
    if (group < vertex_groups) {
        let v = group * SEEKERS + team_of(me);
        beside = 1u;
        look_for(vertex_seeker(v), v < scene.points, face_grid(), me);
    } else {
        seek_edges(scene.all_faces + BESIDE * ((group - vertex_groups) * SEEKERS + team_of(me)), me);
    }
}
