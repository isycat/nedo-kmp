// The two grids that primitives are sorted into when contacts are searched: the triangles', then the edges'. As the
// `CountingEngine` of the NeDO reference (Apache 2.0, see third-party/README.md), a primitive lies in one cell alone,
// that of its box's middle, and whoever looks for it looks as far as half its extent beyond the search distance.
//
// So that a few large primitives do not make every search look far, those over a set extent lie in cells of their own,
// `LARGE_LOG` a side. The cloth's primitives come first, small and large, and the body's follow in cells of their own, so
// that the body need not look through itself, and so that the cells of each fit its own primitives: a body's triangles are
// often several times as large as the cloth's.
//
// The grids have no edges: cell numbers wrap around along each axis, so cloth may be anywhere. Two cells that far apart
// share a bucket, and what the other one holds is told apart by its box.
const LARGE_LOG: u32 = 4u;
const LARGE_CELLS: u32 = 4096u;

// How many parts each size of cell has: one, or two when the mesh has a body.
fn grid_parts() -> u32 {
    return select(1u, 2u, scene.all_faces > scene.faces);
}

// How many cells each of the two grids has.
fn grid_cells() -> u32 {
    return grid_parts() * ((1u << (3u * scene.cells_log)) + LARGE_CELLS);
}

// The first cell of one size and part within a grid.
fn grid_part(large: bool, part: u32) -> u32 {
    let small = 1u << (3u * scene.cells_log);
    return part * (small + LARGE_CELLS) + select(0u, small, large);
}

// How large the small triangles of the cloth, or for part 1 of the body, are at most, and how wide their cells.
fn face_sizes(part: u32) -> vec2<f32> {
    return select(vec2<f32>(scene.face_small, scene.face_cell), vec2<f32>(scene.body_face_small, scene.body_face_cell), part == 1u);
}

// The same for edges.
fn edge_sizes(part: u32) -> vec2<f32> {
    return select(vec2<f32>(scene.edge_small, scene.edge_cell), vec2<f32>(scene.body_edge_small, scene.body_edge_cell), part == 1u);
}

fn cell_of(p: vec3<f32>, width: f32) -> vec3<i32> {
    return vec3<i32>(floor(p / width));
}

// The cell `c` within its size and part, for cells 1 << log a side.
fn bucket(c: vec3<i32>, log: u32) -> u32 {
    let wrapped = vec3<u32>(c & vec3<i32>((1 << log) - 1));
    return wrapped.x | (wrapped.y << log) | (wrapped.z << (2u * log));
}

// Boxes are kept in whole units of 2^-14 m, 0.06 mm, rounded outward. Of each number the lowest 16 bits are enough:
// two boxes less than two metres apart are told apart by them, and any further pair they take for near is measured
// and dropped.
const UNIT: f32 = 0.00006103515625;
const UNITS: f32 = 16384.0;

fn units_below(p: Point) -> vec3<i32> {
    return p.cell * 128 + vec3<i32>(floor(p.rest * UNITS));
}

fn units_above(p: Point) -> vec3<i32> {
    return p.cell * 128 + vec3<i32>(ceil(p.rest * UNITS));
}

// The extra room of a level (room.wgsl) in the same units, rounded up: boxes are grown by it.
fn extra_units(level: u32) -> i32 {
    return i32(ceil(extra_room(level) * UNITS));
}

// Where the lists of the whole mesh start in `net`: the cloth's primitives first, then the body's.
const NET_FACES: u32 = 0u;
const NET_EDGES: u32 = 1u;
// The vertex that stands for each cloth vertex in the filter of contacts between neighbours.
const NET_GROUP: u32 = 2u;
// For each group, the groups too near in the mesh to push against: rows, then their ascending entries.
const NET_NEAR_ROWS: u32 = 3u;
const NET_NEAR: u32 = 4u;
// For each cloth triangle, the groups it stands for.
const NET_FACE_GROUP_ROWS: u32 = 5u;
const NET_FACE_GROUPS: u32 = 6u;
// For each cloth edge, the groups it stands for.
const NET_EDGE_GROUP_ROWS: u32 = 7u;
const NET_EDGE_GROUPS: u32 = 8u;
// For each cloth vertex 64 bits, and for each cloth edge 32, that say which triangles and edges are surely far from it in the
// mesh: those none of whose corners has its bit set there. See GpuSearch.kt.
const NET_VERTEX_MARKS: u32 = 9u;
const NET_EDGE_MARKS: u32 = 10u;

// A number that spreads vertices over 32 bits, of which the highest say which mark is theirs.
fn mixed(v: u32) -> u32 {
    return v * 2654435769u;
}

// Numbers the GPU keeps to decide what to do next. 0: contacts must be searched again.
const CONTROL_SEARCH: u32 = 0u;
// Not zero when a list ran out of room in a search. From then on nothing moves, nothing is searched and no time step
// counts, until the processor has made room and set this back to zero.
const CONTROL_FULL: u32 = 1u;
const CONTROL_VERTEX_PAIRS: u32 = 2u;
const CONTROL_EDGE_PAIRS: u32 = 3u;
// How many searches there have been.
const CONTROL_SEARCHES: u32 = 4u;
// How many pairs with boxes near each other the last search measured.
const CONTROL_VERTEX_CANDIDATES: u32 = 5u;
// How many time steps have been taken: one that met a list with no room is not one of them.
const CONTROL_STEPS: u32 = 6u;
const CONTROL_EDGE_CANDIDATES: u32 = 7u;
// The largest extent along an axis of any triangle, and of any edge, in units, when that is over the small ones'.
const CONTROL_FACE_EXTENT: u32 = 8u;
const CONTROL_EDGE_EXTENT: u32 = 9u;
// How many vertices were stopped at the edge of what the last search allows, in the move since, or have come to it.
const CONTROL_STOPPED: u32 = 10u;
// This bit is set in it when one of them is fast: its velocity takes it further in the step than one search allows.
const STOPPED_FAST: u32 = 0x80000000u;
// How much there has been to go through, for whoever wants to compare ways to search: 64s of listed pairs for those that
// touch and for moves, 64s of pairs measured, and 64s of pairs sorted.
const CONTROL_WORK: u32 = 11u;
// The sixteenth: the last step after which any cloth was fast. See finish.wgsl.

// For each distance band of the pairs of a vertex and a triangle, and then of the pairs of edges, how many pairs its
// list holds up to the end of that band. See bands.wgsl.
const CONTROL_ENDS: u32 = 16u;
// How many pairs the last search found in each band, and then where the next one of each goes while they are sorted.
const CONTROL_TURNS: u32 = 48u;
// What is known of all vertices while pairs are sifted, first for those that touch and then for a move. See sift.wgsl.
const CONTROL_TOUCH: u32 = 80u;
const CONTROL_MOVE: u32 = 96u;

// How many vertices a search for only a few would be for, after the last move. See few.wgsl.
const CONTROL_FEW: u32 = 114u;
// How many of the searches were for only a few.
const CONTROL_FEW_SEARCHES: u32 = 115u;
// Whether the last search was for only a few.
const CONTROL_IS_FEW: u32 = 119u;
// How many vertices, triangles and edges the last of them was for.
const CONTROL_FEW_POINTS: u32 = 116u;
const CONTROL_FEW_FACES: u32 = 117u;
const CONTROL_FEW_EDGES: u32 = 118u;

// The bit of a pair's second number that says the pair pushes apart.
const PUSHES: u32 = 0x80000000u;


// The passes of a search, and those that are to run only after one: over all vertices, over all triangles and edges, over the cells of
// both grids as scan.wgsl takes them, over whoever looks for others (SEEKERS to a workgroup, see seekers.wgsl), over the pairs found, to
// sort them (sort.wgsl), and over pairs in turns, as sift.wgsl makes them and pairs.wgsl.
const OVER_POINTS: u32 = 0u;
const OVER_PRIMITIVES: u32 = 1u;
const OVER_CELLS: u32 = 2u;
const CELLS_A_GROUP: u32 = 4096u;
const OVER_SEEKERS: u32 = 3u;
// How many edges look together.
const BESIDE: u32 = 4u;
const PAIRS_A_GROUP: u32 = 256u;
const OVER_PAIRS: u32 = 4u;
const OVER_STRIDES: u32 = 5u;
