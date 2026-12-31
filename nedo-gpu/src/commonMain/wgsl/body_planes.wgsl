// Finds the nearest point of every part of the body to each cloth vertex, and keeps it as a plane facing out of the
// body. As `Collider.planes` on the processor, which follows the NeDO reference (`nedo/collision/body.py`, Apache
// 2.0, see third-party/nedo). Inside is told by the nearest surface and not by the reference's ray, on purpose: `Collider`
// says why.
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
@group(0) @binding(8) var<storage, read_write> planes: array<vec4<f32>>;

// Closer than this, m, a vertex lies on the body and takes the triangle's own normal.
const TOUCHING: f32 = 1e-7;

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

// The nearest triangle of each part to x, within reach: its number plus one, or zero for none. The one that was
// nearest to vertex v last time is measured first. It is most often still nearest or next to it, and a triangle whose
// ball is further away than what has been found is then passed over. That changes how long it takes, not what is found.
fn nearest(x: Point, v: u32) -> array<u32, PARTS> {
    var best: array<f32, PARTS>;
    var hit: array<u32, PARTS>;
    var worst = 0.0;
    for (var part = 0u; part < PARTS; part++) {
        best[part] = frame[0] * frame[0];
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
        let within = sqrt(worst) + ball.w;
        if (dot(toward, toward) > within * within) {
            continue;
        }
        let squared = squared_distance(x, face);
        let part = body[BODY_PARTS + body[BODY_FACES + 3u * face]];
        if (squared < best[part]) {
            best[part] = squared;
            hit[part] = face + 1u;
            worst = 0.0;
            for (var other = 0u; other < PARTS; other++) {
                worst = max(worst, best[other]);
            }
        }
    }
    return hit;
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

@compute @workgroup_size(64)
fn body_planes(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= scene.cloth) {
        return;
    }
    let x = point(v);
    let moved = way(started(v), x);
    let hit = nearest(x, v);
    for (var part = 0u; part < PARTS; part++) {
        let at = 2u * (v * PARTS + part);
        if (hit[part] == 0u) {
            planes[at] = vec4<f32>();
            planes[at + 1u] = vec4<f32>();
            continue;
        }
        let face = hit[part] - 1u;
        let corners = BODY_FACES + 3u * face;
        let ia = body[corners];
        let ib = body[corners + 1u];
        let ic = body[corners + 2u];
        let found = closest_on_triangle(vec3<f32>(), seen(x, ia), seen(x, ib), seen(x, ic));
        let distance = length(found.offset);
        // Outside, the plane faces the vertex. Inside, it faces away, so that the vertex is pushed back out.
        var normal = vec3<f32>();
        if (distance > TOUCHING) {
            normal = select(-1.0, 1.0, dot(found.offset, outward(face, found.weights)) >= 0.0) * found.offset / distance;
        } else {
            normal = face_normal(face);
        }
        let displacement = found.weights.x * way(started(scene.cloth + ia), body_point(ia)) +
            found.weights.y * way(started(scene.cloth + ib), body_point(ib)) +
            found.weights.z * way(started(scene.cloth + ic), body_point(ic));
        planes[at] = vec4<f32>(normal, dot(found.offset - moved, normal));
        planes[at + 1u] = vec4<f32>(displacement, f32(hit[part]));
    }
}
