// Sorts the body's triangles into its grid: each is counted in the cells its box overlaps, and once the counts have
// been added up (scan.wgsl) each is written into the lists of those cells. A box reaches the distance within which
// the body is looked for beyond its triangle, so a vertex need only look in its own cell.
@group(0) @binding(1) var<storage, read> pose: array<i32>;
@group(0) @binding(2) var<storage, read> body: array<u32>;
// The distance within which the body is looked for, and the width of a cell, m.
@group(0) @binding(3) var<storage, read> frame: array<f32>;
@group(0) @binding(4) var<storage, read_write> tally: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> starts: array<u32>;
// First four numbers for each triangle, the middle and the radius of a ball around it, m, and then the lists.
@group(0) @binding(6) var<storage, read_write> items: array<u32>;

// How much larger a ball is made for each metre its middle is from the origin: more than rounding makes of it.
const BALL_SLACK: f32 = 1e-6;

fn corner(v: u32) -> vec3<f32> {
    let i = 6u * v;
    return coordinates(Point(
        vec3<i32>(pose[i], pose[i + 1u], pose[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(pose[i + 3u], pose[i + 4u], pose[i + 5u])),
    ));
}

// The first cell the box of triangle f overlaps, and how many it overlaps along each axis.
struct Cover {
    low: vec3<i32>,
    across: vec3<i32>,
}

fn cover(f: u32) -> Cover {
    let at = BODY_FACES + 3u * f;
    let a = corner(body[at]);
    let b = corner(body[at + 1u]);
    let c = corner(body[at + 2u]);
    let low = body_cell(min(a, min(b, c)) - frame[0], frame[1]);
    let high = body_cell(max(a, max(b, c)) + frame[0], frame[1]);
    return Cover(low, min(high - low + vec3<i32>(1), vec3<i32>(1 << BODY_CELLS_LOG)));
}

@compute @workgroup_size(64)
fn body_count(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= BODY_FACE_COUNT) {
        return;
    }
    let over = cover(id.x);
    for (var z = 0; z < over.across.z; z++) {
        for (var y = 0; y < over.across.y; y++) {
            for (var x = 0; x < over.across.x; x++) {
                atomicAdd(&tally[body_bucket(over.low + vec3<i32>(x, y, z))], 1u);
            }
        }
    }
}

// The ball lies around the middle of the triangle's box, which is near enough to the smallest one there is.
fn put_ball(f: u32) {
    let at = BODY_FACES + 3u * f;
    let a = corner(body[at]);
    let b = corner(body[at + 1u]);
    let c = corner(body[at + 2u]);
    let middle = 0.5 * (min(a, min(b, c)) + max(a, max(b, c)));
    let radius = sqrt(max(dot(a - middle, a - middle), max(dot(b - middle, b - middle), dot(c - middle, c - middle))));
    let far = abs(middle.x) + abs(middle.y) + abs(middle.z) + 1.0;
    items[4u * f] = bitcast<u32>(middle.x);
    items[4u * f + 1u] = bitcast<u32>(middle.y);
    items[4u * f + 2u] = bitcast<u32>(middle.z);
    items[4u * f + 3u] = bitcast<u32>(radius + BALL_SLACK * far);
}

@compute @workgroup_size(64)
fn body_fill(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= BODY_FACE_COUNT) {
        return;
    }
    put_ball(id.x);
    let over = cover(id.x);
    for (var z = 0; z < over.across.z; z++) {
        for (var y = 0; y < over.across.y; y++) {
            for (var x = 0; x < over.across.x; x++) {
                let cell = body_bucket(over.low + vec3<i32>(x, y, z));
                let at = BODY_BALLS + starts[cell] + atomicSub(&tally[cell], 1u) - 1u;
                if (at < arrayLength(&items)) {
                    items[at] = id.x;
                }
            }
        }
    }
}
