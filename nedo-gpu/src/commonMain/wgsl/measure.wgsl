// Measures one pair of primitives: whether it is within the search distance, in which band, and whether it pushes apart. For a
// program that has where vertices are as `spots`, with their levels, and the lists of the whole mesh as `net`.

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

// Vertex v and a triangle, given by its corners and its number.
fn measured(v: u32, face: vec4<u32>) -> vec2<u32> {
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

// Two edges, each given by its ends, its number and its marks.
fn measured_edges(mine: vec4<u32>, theirs: vec4<u32>) -> vec2<u32> {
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
