// Finds the nearest point of every part of the body to each cloth vertex, and keeps it as a plane facing out of the
// body. As `Collider.planes` on the processor, which follows the NeDO reference (`nedo/collision/body.py`, Apache
// 2.0, see third-party/nedo). Inside is told by the nearest surface and not by the reference's ray, on purpose: `Collider`
// says why.
// Where the cloth is. If GOING, instead where its velocity takes it in the step that begins, and it is where it started.
@group(0) @binding(1) var<storage, read> positions: array<i32>;
// Where the cloth's vertices, and then the body's, were when the step began.
@group(0) @binding(2) var<storage, read> origin: array<i32>;
// Where the body is going during this step, one position per body vertex.
@group(0) @binding(3) var<storage, read> pose: array<i32>;
@group(0) @binding(4) var<storage, read> body: array<u32>;
@group(0) @binding(5) var<storage, read> frame: array<f32>;
@group(0) @binding(6) var<storage, read> starts: array<u32>;
// A ball around each triangle, and then the lists. See body_sort.wgsl.
@group(0) @binding(7) var<storage, read> items: array<u32>;
// Two numbers of four for each vertex and part. The first is the unit normal and how far in front of the plane the
// vertex was when the step began. The second is how far that point of the body moves during the step, and the
// number of the triangle it is on plus one, or zero where there is no plane.
//
// Behind all of those lie four more for each vertex and part, for the looks that follow. The first is where the vertex
// was when the body was last searched, and the number of the pose that was for. The second is how far the vertex may go
// from there until any triangle but the two nearest can be the nearest, how far until any but the eight nearest can, and how
// far until any can push it, or a number below zero where it isn't known to be outside the body. The last two are the
// numbers of the eight nearest triangles plus one, the nearest first, and zero where there are fewer within reach.
//
// Eight, since as many as six share a corner of the body and are as near as each other to what it is nearest to. A GPU
// works on 32 vertices or so at a time, and all wait for one that the body must be searched for again. With two kept that were
// one in a hundred, and a third of the time of all looks. With eight there is hardly ever one.
@group(0) @binding(8) var<storage, read_write> planes: array<vec4<f32>>;

// Closer than this, m, a vertex lies on the body and takes the triangle's own normal.
const TOUCHING: f32 = 1e-7;

// The most places on a vertex's way that the body is looked for from, one for each time the reach that it goes.
const MOST_LOOKS: u32 = 16u;

// Less than this, m, is lost to rounding in where a vertex was and in distances.
const ROUNDED: f32 = 4e-6;

// How far in front of its plane a vertex counts as that no triangle can push, m.
const OUT_OF_REACH: f32 = 1000.0;
const NO_CELL: u32 = 0xffffffffu;

fn point(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(positions[i], positions[i + 1u], positions[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(positions[i + 3u], positions[i + 4u], positions[i + 5u])),
    );
}

fn started(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(origin[i], origin[i + 1u], origin[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(origin[i + 3u], origin[i + 4u], origin[i + 5u])),
    );
}

fn body_point(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(pose[i], pose[i + 1u], pose[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(pose[i + 3u], pose[i + 4u], pose[i + 5u])),
    );
}

// A body vertex as seen from x.
fn seen(x: Point, b: u32) -> vec3<f32> {
    return way(x, body_point(b));
}

fn squared_distance(x: Point, face: u32) -> f32 {
    let corners = BODY_FACES + 3u * face;
    let found = closest_on_triangle(vec3<f32>(), seen(x, body[corners]), seen(x, body[corners + 1u]), seen(x, body[corners + 2u]));
    return dot(found.offset, found.offset);
}

// Whether a triangle, its number plus one, comes before another by how near it is. Of two as near as each other, as those that share the
// nearest corner are, it is the one with the lower number: which is met first differs from run to run (body_sort.wgsl), and with
// it the rounding of everything that follows. Zero stands for none, which no triangle as far as the reach comes before.
fn comes_before(squared: f32, hit: u32, other: f32, other_hit: u32) -> bool {
    return squared < other || (squared == other && hit < other_hit);
}

// The same for each of four others.
fn comes_before_each(squared: f32, hit: u32, others: vec4<f32>, other_hits: vec4<u32>) -> vec4<bool> {
    return (vec4<f32>(squared) < others) | ((vec4<f32>(squared) == others) & (vec4<u32>(hit) < other_hits));
}

// The nearest triangle of each part to x, within reach of x or of its way to x + going: its number plus one, or zero for
// none. The one that was
// nearest to vertex v last time is measured first. It is most often still nearest or next to it, and a triangle whose
// ball is further away than what has been found is then passed over. That changes how long it takes, not what is found.
fn nearest(x: Point, v: u32, going: vec3<f32>) -> array<u32, PART_ROOM> {
    var best: array<f32, PART_ROOM>;
    var hit: array<u32, PART_ROOM>;
    var worst = 0.0;
    // A cell lists the triangles within reach of any point in it. A vertex that goes no further than half the reach sees
    // enough from where it is. One that goes further looks along its way as well, or it would be past the body before it is seen.
    let far = length(going);
    let more = min(u32(ceil(max(far / frame[0] - 0.5, 0.0))), MOST_LOOKS);
    let within = frame[0] + select(0.0, far, more > 0u);
    for (var part = 0u; part < PARTS; part++) {
        best[part] = within * within;
        let last = u32(planes[2u * (v * PARTS + part) + 1u].w);
        if (last != 0u) {
            let squared = squared_distance(x, last - 1u);
            if (squared < best[part]) {
                best[part] = squared;
                hit[part] = last;
            }
        }
        worst = max(worst, best[part]);
    }
    let at = coordinates(x);
    var seen_last = NO_CELL;
    for (var look = 0u; look <= more; look++) {
        let cell = body_bucket(body_cell(at + going * (f32(look) / f32(max(more, 1u))), frame[1]));
        if (cell == seen_last) {
            continue;
        }
        seen_last = cell;
        let first = starts[cell];
        let end = starts[cell + 1u];
        for (var nth = 0u; nth < MANY; nth++) {
            let n = first + nth;
            if (n >= end) {
                break;
            }
            let face = items[BODY_BALLS + n];
            let ball = bitcast<vec4<f32>>(vec4<u32>(items[4u * face], items[4u * face + 1u], items[4u * face + 2u], items[4u * face + 3u]));
            let toward = ball.xyz - at;
            let touching = sqrt(worst) + ball.w;
            if (dot(toward, toward) > touching * touching) {
                continue;
            }
            let squared = squared_distance(x, face);
            let part = body[BODY_PARTS + body[BODY_FACES + 3u * face]];
            if (comes_before(squared, face + 1u, best[part], hit[part])) {
                best[part] = squared;
                hit[part] = face + 1u;
                worst = 0.0;
                for (var other = 0u; other < PARTS; other++) {
                    worst = max(worst, best[other]);
                }
            }
        }
    }
    return hit;
}

// The eight triangles of a part that are nearest to a vertex, the nearest first: their numbers plus one, or zero, and the squares
// of their distances. `next` is that of the ninth. All that are not among them are at least as far as that.
struct Nearest {
    close: vec4<f32>,
    further: vec4<f32>,
    next: f32,
    hits: vec4<u32>,
    more: vec4<u32>,
}

// Puts a triangle in its place among the nearest, if it is one of them.
fn put_in(found: ptr<function, Nearest>, squared: f32, hit: u32) {
    let close = (*found).close;
    let further = (*found).further;
    if (squared > (*found).next) {
        return;
    }
    // Each place takes what was before it where the new one goes before that, and the new one where it goes right there.
    let before_close = vec4<f32>(-1.0, close.xyz);
    let before_further = vec4<f32>(close.w, further.xyz);
    (*found).next = min((*found).next, max(further.w, squared));
    (*found).close = min(close, max(before_close, vec4<f32>(squared)));
    (*found).further = min(further, max(before_further, vec4<f32>(squared)));
    let hits = (*found).hits;
    let more = (*found).more;
    let hits_before = vec4<u32>(0u, hits.xyz);
    let more_before = vec4<u32>(hits.w, more.xyz);
    let pushed_close = select(vec4<u32>(hit), hits_before, comes_before_each(squared, hit, before_close, hits_before));
    let pushed_further = select(vec4<u32>(hit), more_before, comes_before_each(squared, hit, before_further, more_before));
    (*found).hits = select(hits, pushed_close, comes_before_each(squared, hit, close, hits));
    (*found).more = select(more, pushed_further, comes_before_each(squared, hit, further, more));
}

// What `planes` keeps for later looks of x, which lies at `at`: see there. The triangles that were nearest last time are
// measured first, as in `nearest`.
struct Kept {
    spares: vec4<f32>,
    hits: vec4<u32>,
    more: vec4<u32>,
}

fn nearby(x: Point, at: vec3<f32>, part: u32, known: vec4<u32>, more_known: vec4<u32>) -> Kept {
    let reach = vec4<f32>(frame[0] * frame[0]);
    var found = Nearest(reach, reach, reach.x, vec4<u32>(), vec4<u32>());
    // How far away all others are at least. One that the cell doesn't list is out of reach from anywhere in it.
    let within_cell = at - frame[1] * vec3<f32>(body_cell(at, frame[1]));
    let to_side = min(within_cell, frame[1] - within_cell);
    var others = frame[0] + min(to_side.x, min(to_side.y, to_side.z));
    for (var nth = 0u; nth < 8u; nth++) {
        let last = select(more_known[nth & 3u], known[nth & 3u], nth < 4u);
        if (last == 0u) {
            break;
        }
        put_in(&found, squared_distance(x, last - 1u), last);
    }
    let cell = body_bucket(body_cell(at, frame[1]));
    let first = starts[cell];
    let end = starts[cell + 1u];
    for (var nth = 0u; nth < MANY; nth++) {
        let n = first + nth;
        if (n >= end) {
            break;
        }
        let face = items[BODY_BALLS + n];
        let ball = bitcast<vec4<f32>>(vec4<u32>(items[4u * face], items[4u * face + 1u], items[4u * face + 2u], items[4u * face + 3u]));
        let toward = ball.xyz - at;
        if (PARTS > 1u && body[BODY_PARTS + body[BODY_FACES + 3u * face]] != part) {
            continue;
        }
        let touching = sqrt(found.next) + ball.w;
        if (dot(toward, toward) > touching * touching) {
            if (found.hits.x == 0u) {
                others = min(others, length(toward) - ball.w);
            }
            continue;
        }
        let squared = squared_distance(x, face);
        if (found.hits.x == 0u) {
            others = min(others, sqrt(squared));
        }
        // Those that are known were put in above.
        if (!(any(known == vec4<u32>(face + 1u)) || any(more_known == vec4<u32>(face + 1u)))) {
            put_in(&found, squared, face + 1u);
        }
    }
    if (found.hits.x == 0u) {
        // There is none until x is within reach of the nearest.
        let until = others - frame[0] - ROUNDED;
        return Kept(vec4<f32>(until, until, max(frame[0] - scene.body_radius - ROUNDED, 0.0), 0.0), found.hits, found.more);
    }
    // While x goes some way, the nearest triangle can come to be that much further away and another that much nearer.
    let near = sqrt(found.close.x);
    return Kept(
        vec4<f32>(
            0.5 * (sqrt(found.close.z) - near) - ROUNDED, 0.5 * (sqrt(found.next) - near) - ROUNDED,
            max(near - scene.body_radius - ROUNDED, 0.0), 0.0,
        ),
        found.hits, found.more,
    );
}

// The unit normal of a triangle of the body.
fn face_normal(face: u32) -> vec3<f32> {
    let corners = BODY_FACES + 3u * face;
    let a = body_point(body[corners]);
    let n = cross(way(a, body_point(body[corners + 1u])), way(a, body_point(body[corners + 2u])));
    let size = length(n);
    return select(vec3<f32>(), n / size, size > 0.0);
}

// The outward direction at the point of a triangle that its corners share by `weights`: the triangle's normal inside
// it, and the sum of the normals around the edge or vertex the point lies on, which tells inside from outside where
// a triangle's own normal does not. Around a vertex each triangle counts by its angle there.
fn outward(face: u32, weights: vec3<f32>) -> vec3<f32> {
    let on = weights > vec3<f32>();
    let count = u32(on.x) + u32(on.y) + u32(on.z);
    if (count == 3u) {
        return face_normal(face);
    }
    var sum = vec3<f32>();
    if (count == 1u) {
        let v = body[BODY_FACES + 3u * face + select(select(2u, 1u, on.y), 0u, on.x)];
        let first = body[BODY_AROUND_ROWS + v];
        let end = body[BODY_AROUND_ROWS + v + 1u];
        for (var nth = 0u; nth < MANY; nth++) {
            let n = first + nth;
            if (n >= end) {
                break;
            }
            // A half-edge that starts at the vertex: its triangle, and the corner it is.
            let half = body[BODY_AROUND + n];
            let corners = BODY_FACES + 3u * (half / 3u);
            let a = body_point(v);
            let u = way(a, body_point(body[corners + (half + 1u) % 3u]));
            let w = way(a, body_point(body[corners + (half + 2u) % 3u]));
            let size = length(u) * length(w);
            if (size > 0.0) {
                sum += acos(clamp(dot(u, w) / size, -1.0, 1.0)) * face_normal(half / 3u);
            }
        }
        return sum;
    }
    // The edge from corner k to the next is the one whose two ends both carry weight.
    let edge = body[BODY_FACE_EDGES + 3u * face + select(select(2u, 1u, !on.x), 0u, !on.z)];
    let first = body[BODY_BESIDE_ROWS + edge];
    let end = body[BODY_BESIDE_ROWS + edge + 1u];
    for (var nth = 0u; nth < MANY; nth++) {
        let n = first + nth;
        if (n >= end) {
            break;
        }
        sum += face_normal(body[BODY_BESIDE + n]);
    }
    return sum;
}

// Writes down the plane of triangle `hit` less one as seen from x, which has `moved` since the step began, or that there
// is none. Says whether x lies in front of it.
fn keep_plane(x: Point, moved: vec3<f32>, mine: u32, hit: u32) -> bool {
    let at = 2u * mine;
    if (hit == 0u) {
        planes[at] = vec4<f32>();
        planes[at + 1u] = vec4<f32>();
        return false;
    }
    let face = hit - 1u;
    let corners = BODY_FACES + 3u * face;
    let ia = body[corners];
    let ib = body[corners + 1u];
    let ic = body[corners + 2u];
    let found = closest_on_triangle(vec3<f32>(), seen(x, ia), seen(x, ib), seen(x, ic));
    let distance = length(found.offset);
    // Outside, the plane faces the vertex. Inside, it faces away, so that the vertex is pushed back out.
    var outside = false;
    var normal = vec3<f32>();
    if (distance > TOUCHING) {
        outside = dot(found.offset, outward(face, found.weights)) >= 0.0;
        normal = select(-1.0, 1.0, outside) * found.offset / distance;
    } else {
        normal = face_normal(face);
    }
    let displacement = found.weights.x * way(started(scene.cloth + ia), body_point(ia)) +
        found.weights.y * way(started(scene.cloth + ib), body_point(ib)) +
        found.weights.z * way(started(scene.cloth + ic), body_point(ic));
    planes[at] = vec4<f32>(normal, dot(found.offset - moved, normal));
    planes[at + 1u] = vec4<f32>(displacement, f32(hit));
    return outside;
}

// Whether vertex v is held where it is told to go, and no push on it is asked for: see GpuSolver.solveOnly. 16 vertices to a number, which a
// float holds exactly.
fn is_led(v: u32) -> bool {
    return ((u32(frame[4u + v / 16u]) >> (v % 16u)) & 1u) != 0u;
}

@compute @workgroup_size(64)
fn body_planes(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= scene.cloth || (PASSES_LED && is_led(v))) {
        return;
    }
    var x = point(v);
    var moved = way(started(v), x);
    var going = vec3<f32>();
    if (GOING) {
        x = started(v);
        going = moved;
        moved = vec3<f32>();
    }
    if (GOING) {
        let hit = nearest(x, v, going);
        for (var part = 0u; part < PARTS; part++) {
            keep_plane(x, moved, v * PARTS + part, hit[part]);
        }
        return;
    }
    let here = coordinates(x);
    for (var part = 0u; part < PARTS; part++) {
        let mine = v * PARTS + part;
        let kept = 2u * scene.cloth * PARTS + 4u * mine;
        let then = planes[kept];
        let spares = planes[kept + 1u];
        let gone = length(here - then.xyz);
        let known = then.w == frame[2];
        if (known && gone < spares.z) {
            // Nothing can push it here. What it has is from another place, and may be from another step.
            if (planes[2u * mine].w != OUT_OF_REACH) {
                planes[2u * mine].w = OUT_OF_REACH;
            }
            continue;
        }
        let hits = vec4<u32>(planes[kept + 2u]);
        if (!known || gone > spares.y) {
            // Inside the body a triangle pushes from however far, so there only the nearest will do. Where there is none
            // within reach, the vertex is outside if it was so before, and it and the body have not gone so far since,
            // in this pose or from the last, that it may be deep inside now.
            let is_recent = then.w != 0.0 && then.w >= frame[2] - 1.0;
            var outside = is_recent && spares.z >= 0.0 && gone + frame[3] < frame[0];
            var near = nearby(x, here, part, hits, vec4<u32>(planes[kept + 3u]));
            let side = keep_plane(x, moved, mine, near.hits.x);
            if (near.hits.x != 0u) {
                outside = side;
            }
            if (!outside) {
                near.spares.z = -1.0;
            }
            planes[kept] = vec4<f32>(here, frame[2]);
            planes[kept + 1u] = near.spares;
            planes[kept + 2u] = vec4<f32>(near.hits);
            planes[kept + 3u] = vec4<f32>(near.more);
            continue;
        }
        if (hits.x == 0u) {
            if (planes[2u * mine + 1u].w != 0.0) {
                keep_plane(x, moved, mine, 0u);
            }
            continue;
        }
        var hit = hits.x;
        var best = squared_distance(x, hit - 1u);
        var more = vec4<u32>();
        var count = 2u;
        if (gone > spares.x) {
            more = vec4<u32>(planes[kept + 3u]);
            count = 8u;
        }
        for (var nth = 1u; nth < count; nth++) {
            let other = select(more[nth & 3u], hits[nth & 3u], nth < 4u);
            if (other == 0u) {
                break;
            }
            let squared = squared_distance(x, other - 1u);
            if (comes_before(squared, other, best, hit)) {
                best = squared;
                hit = other;
            }
        }
        keep_plane(x, moved, mine, hit);
    }
}
