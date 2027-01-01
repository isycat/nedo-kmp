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

// Below this squared length, m², an edge is a point.
const POINT_SIZE: f32 = 1e-18;

// Whether the ascending row of `group` in the list of near groups holds `other`.
fn near(group: u32, other: u32) -> bool {
    var low = net[net[NET_NEAR_ROWS] + group];
    var high = net[net[NET_NEAR_ROWS] + group + 1u];
    // Halving 32 bits takes no more turns than that.
    for (var halving = 0u; halving < 33u; halving++) {
        if (low >= high) {
            break;
        }
        let middle = (low + high) / 2u;
        let item = net[net[NET_NEAR] + middle];
        if (item == other) {
            return true;
        }
        if (item < other) {
            low = middle + 1u;
        } else {
            high = middle;
        }
    }
    return false;
}

// Whether a cloth triangle with these corners may be anything but apart from a cloth vertex in the mesh. Two numbers next to
// each other tell it for most, where vertex_face_apart reads some thirty.
fn may_be_near(v: u32, corners: vec3<u32>) -> bool {
    let at = net[NET_VERTEX_MARKS] + 2u * v;
    let marks = vec2<u32>(net[at], net[at + 1u]);
    let bits = mixed3(corners) >> vec3<u32>(26u);
    let words = select(vec3<u32>(marks.x), vec3<u32>(marks.y), bits >= vec3<u32>(32u));
    return any(((words >> (bits & vec3<u32>(31u))) & vec3<u32>(1u)) != vec3<u32>(0u));
}

fn mixed3(v: vec3<u32>) -> vec3<u32> {
    return vec3<u32>(mixed(v.x), mixed(v.y), mixed(v.z));
}

// Whether an edge with these ends may be anything but apart from the edge that has these marks.
fn is_marked(marks: u32, ends: vec2<u32>) -> bool {
    return (((marks >> (mixed(ends.x) >> 27u)) | (marks >> (mixed(ends.y) >> 27u))) & 1u) != 0u;
}

// How a cloth vertex and a cloth triangle stand in the mesh: 0 when they share a vertex or a seam joins them, 1 when
// they are neighbours, 2 when they are apart.
fn vertex_face_apart(v: u32, f: u32) -> u32 {
    let group = net[net[NET_GROUP] + v];
    var apart = 2u;
    let first = net[net[NET_FACE_GROUP_ROWS] + f];
    let end = net[net[NET_FACE_GROUP_ROWS] + f + 1u];
    for (var nth = 0u; nth < MANY; nth++) {
        let i = first + nth;
        if (i >= end) {
            break;
        }
        let member = net[net[NET_FACE_GROUPS] + i];
        if (member == group) {
            return 0u;
        }
        if (near(group, member)) {
            apart = 1u;
        }
    }
    return apart;
}

// The same for two cloth edges.
fn edge_edge_apart(first: u32, second: u32) -> u32 {
    var apart = 2u;
    let rows = net[NET_EDGE_GROUP_ROWS];
    let my_end = net[rows + first + 1u];
    let their_first = net[rows + second];
    let their_end = net[rows + second + 1u];
    let my_first = net[rows + first];
    for (var nth = 0u; nth < MANY; nth++) {
        let i = my_first + nth;
        if (i >= my_end) {
            break;
        }
        let mine = net[net[NET_EDGE_GROUPS] + i];
        for (var other = 0u; other < MANY; other++) {
            let j = their_first + other;
            if (j >= their_end) {
                break;
            }
            let theirs = net[net[NET_EDGE_GROUPS] + j];
            if (mine == theirs) {
                return 0u;
            }
            if (near(mine, theirs)) {
                apart = 1u;
            }
        }
    }
    return apart;
}

// Says that a candidate is no pair.
const NONE: vec2<u32> = vec2<u32>(0xffffffffu);

// A pair whose primitives stand `apart` in the mesh and lie `distance` from each other, less the extra room of both (room.wgsl).
fn pair_of(first: u32, second: u32, apart: u32, distance: f32) -> vec2<u32> {
    if (apart == 0u) {
        return NONE;
    }
    return vec2<u32>(first, second | (band_of(distance) << BAND_SHIFT) | select(0u, PUSHES, apart == 2u));
}

fn vertex_pair(candidate: vec2<u32>) -> vec2<u32> {
    let v = candidate.x;
    let face = names[candidate.y];
    let x = spots[v];
    let a = between(x, spots[face.x]);
    let b = between(x, spots[face.y]);
    let c = between(x, spots[face.z]);
    // Many candidates are already too far from the triangle's plane, as the NeDO reference has it. A triangle that is
    // nearly a line has no plane to speak of, and rounding must lose no pair: hence the little extra.
    let ab = b - a;
    let ac = c - a;
    let normal = cross(ab, ac);
    let size = dot(normal, normal);
    let height = dot(normal, a);
    let extra = extra_room(level_of(x)) + extra_room(max(level_of(spots[face.x]), max(level_of(spots[face.y]), level_of(spots[face.z]))));
    let within = scene.query + extra;
    if (size > 1e-4 * dot(ab, ab) * dot(ac, ac) && height * height > 1.001 * within * within * size) {
        return NONE;
    }
    let nearest = closest_on_triangle(vec3<f32>(), a, b, c);
    let squared = dot(nearest.offset, nearest.offset);
    if (squared >= within * within) {
        return NONE;
    }
    var apart = 2u;
    if (v < scene.cloth && face.w < scene.faces && may_be_near(v, face.xyz)) {
        apart = vertex_face_apart(v, face.w);
    }
    return pair_of(v, face.w, apart, sqrt(squared) - extra);
}

fn edge_pair(candidate: vec2<u32>) -> vec2<u32> {
    let mine = names[candidate.x];
    let theirs = names[candidate.y];
    // Measured from the lower number's side, so that whichever edge comes first in the grid, the answer is the same.
    let first = select(theirs, mine, mine.z < theirs.z);
    let second = select(mine, theirs, mine.z < theirs.z);
    let p = spots[first.x];
    let q = between(p, spots[first.y]);
    let c = between(p, spots[second.x]);
    let d = between(p, spots[second.y]);
    let gap = edges_apart(vec3<f32>(), q, c, d, closest_between_edges(vec3<f32>(), q, c, d, POINT_SIZE));
    let squared = dot(gap, gap);
    let extra = extra_room(max(level_of(p), level_of(spots[first.y]))) + extra_room(max(level_of(spots[second.x]), level_of(spots[second.y])));
    let within = scene.query + extra;
    if (squared >= within * within) {
        return NONE;
    }
    var apart = 2u;
    // Being near goes both ways, so both have to be marked.
    if (second.z < scene.edges && is_marked(first.w, second.xy) && is_marked(second.w, first.xy)) {
        apart = edge_edge_apart(first.z, second.z);
    }
    return pair_of(first.z, second.z, apart, sqrt(squared) - extra);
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
