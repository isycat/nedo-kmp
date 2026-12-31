// Finds a plane between two primitives that are apart: a vertex and a triangle, or two edges. The plane is certified,
// not assumed: a direction counts only when every point of one primitive lies strictly beyond every point of the
// other along it. As `Separator` on the processor.
//
// Ported from `nedo/collision/separators.py` of the NeDO reference, which adapted it from Newton
// (Copyright (c) 2025-2026 The Newton Developers, Apache 2.0; see third-party/README.md).

// Below this length, m, a vector has no direction.
const NO_LENGTH: f32 = 1e-9;
// Two directions whose cross product is shorter than the square root of this times their lengths are parallel.
const PARALLEL: f32 = 1e-8;

// A plane between two primitives: the unit direction from the second primitive to the first, the point of the second
// furthest along it, and the distance between the two along it, which is zero when no plane was found.
struct Parting {
    normal: vec3<f32>,
    support: vec3<f32>,
    gap: f32,
}

// Whether `axis`, turned by `turn`, separates the first `near_count` points of `near` from the first `far_count`
// points of `far`. A parting with no gap says it does not.
fn certify(axis: vec3<f32>, turn: f32, near: array<vec3<f32>, 2>, near_count: u32, far: array<vec3<f32>, 3>, far_count: u32) -> Parting {
    let size = length(axis);
    if (size <= NO_LENGTH) {
        return Parting();
    }
    let tried = turn * axis / size;
    var nearest = dot(tried, near[0] - far[0]);
    if (near_count > 1u) {
        nearest = min(nearest, dot(tried, near[1] - far[0]));
    }
    var furthest = 0.0;
    var support = far[0];
    for (var k = 1u; k < 3u; k++) {
        if (k >= far_count) {
            break;
        }
        let along = dot(tried, far[k] - far[0]);
        if (along > furthest) {
            furthest = along;
            support = far[k];
        }
    }
    return Parting(tried, support, max(nearest - furthest, 0.0));
}

// The better of `best` and what `axis` separates the points by, either way round.
fn better(best: Parting, axis: vec3<f32>, near: array<vec3<f32>, 2>, near_count: u32, far: array<vec3<f32>, 3>, far_count: u32) -> Parting {
    var tried = certify(axis, 1.0, near, near_count, far, far_count);
    if (tried.gap <= 0.0) {
        tried = certify(axis, -1.0, near, near_count, far, far_count);
    }
    if (tried.gap > best.gap) {
        return tried;
    }
    return best;
}

// The unit cross product of u and v, or zero when either has no length or they are parallel.
fn feature_cross(u: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    let c = cross(u, v);
    let u2 = dot(u, u);
    let v2 = dot(v, v);
    let c2 = dot(c, c);
    if (u2 > NO_LENGTH * NO_LENGTH && v2 > NO_LENGTH * NO_LENGTH && c2 > PARALLEL * u2 * v2) {
        return c / sqrt(c2);
    }
    return vec3<f32>();
}

// `turn` times the vector from the closest point of the segment a-b to the point p.
fn off_segment(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, turn: f32) -> vec3<f32> {
    let d = b - a;
    let d2 = dot(d, d);
    var t = 0.0;
    if (d2 > NO_LENGTH * NO_LENGTH) {
        // Measured from the nearer end, which loses fewer digits.
        if (dot(p - a, p - a) <= dot(p - b, p - b)) {
            t = clamp(dot(p - a, d) / d2, 0.0, 1.0);
        } else {
            t = 1.0 - clamp(-dot(p - b, d) / d2, 0.0, 1.0);
        }
    }
    return turn * (p - a - t * d);
}

// `first` with its part along the edge d removed.
fn across_edge(first: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    let d2 = dot(d, d);
    if (d2 > NO_LENGTH * NO_LENGTH) {
        return first - dot(first, d) / d2 * d;
    }
    return vec3<f32>();
}

// A plane between the vertex p and the triangle a-b-c.
fn part_vertex_triangle(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, margin: f32) -> Parting {
    let near = array<vec3<f32>, 2>(p, p);
    let far = array<vec3<f32>, 3>(a, b, c);
    var best = better(Parting(), closest_on_triangle(p, a, b, c).offset, near, 1u, far, 3u);
    if (best.gap >= 2.0 * margin) {
        return best;
    }
    // The closest point gave no clear plane: try the triangle's own plane and the planes through its sides.
    let face = feature_cross(b - a, c - a);
    best = better(best, face, near, 1u, far, 3u);
    best = better(best, cross(face, b - a), near, 1u, far, 3u);
    best = better(best, cross(face, c - a), near, 1u, far, 3u);
    return better(best, cross(face, c - b), near, 1u, far, 3u);
}

// A plane between the edges a0-a1 and b0-b1.
fn part_edges(a0: vec3<f32>, a1: vec3<f32>, b0: vec3<f32>, b1: vec3<f32>, margin: f32) -> Parting {
    let near = array<vec3<f32>, 2>(a0, a1);
    let far = array<vec3<f32>, 3>(b0, b1, b1);
    let first = edges_apart(a0, a1, b0, b1, closest_between_edges(a0, a1, b0, b1, NO_LENGTH * NO_LENGTH));
    var best = better(Parting(), first, near, 2u, far, 2u);
    if (best.gap >= 2.0 * margin) {
        return best;
    }
    best = better(best, feature_cross(b1 - b0, a1 - a0), near, 2u, far, 2u);
    best = better(best, off_segment(a0, b0, b1, 1.0), near, 2u, far, 2u);
    best = better(best, off_segment(a1, b0, b1, 1.0), near, 2u, far, 2u);
    best = better(best, off_segment(b0, a0, a1, -1.0), near, 2u, far, 2u);
    best = better(best, off_segment(b1, a0, a1, -1.0), near, 2u, far, 2u);
    best = better(best, across_edge(first, a1 - a0), near, 2u, far, 2u);
    return better(best, across_edge(first, b1 - b0), near, 2u, far, 2u);
}
