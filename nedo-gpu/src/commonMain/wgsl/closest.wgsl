// Closest points between the primitives of a triangle mesh. Ported from `triangle_closest_point` of the NeDO reference
// and `closest_point_edge_edge` of Warp (both Apache 2.0, see third-party/README.md), as `Closest` on the processor.

// The point of a triangle closest to a point p: how far p is from it, and which way, and how the triangle's three
// corners share it.
//
// The way from the closest point to p is worked out by itself, not as p less the point: p is often a hundred times
// further from the triangle's corners than from the triangle, and in 32-bit floats the difference of two such long
// ways keeps too few digits to say which way a contact pushes.
struct OnTriangle {
    offset: vec3<f32>,
    weights: vec3<f32>,
}

// The part of w that lies across the direction e, whose squared length is given.
fn across(w: vec3<f32>, e: vec3<f32>, length_squared: f32) -> vec3<f32> {
    return cross(e, cross(w, e)) / length_squared;
}

// The point of the side i-j closest to p: how far along the side it lies, and the way from it to p. A side without
// length gives a negative number for how far along.
struct OnSide {
    along: f32,
    offset: vec3<f32>,
}

fn on_side(p: vec3<f32>, i: vec3<f32>, j: vec3<f32>) -> OnSide {
    let e = j - i;
    let length_squared = dot(e, e);
    if (length_squared <= 0.0) {
        return OnSide(-1.0, vec3<f32>());
    }
    let along = clamp(dot(p - i, e) / length_squared, 0.0, 1.0);
    if (along <= 0.0) {
        return OnSide(0.0, p - i);
    }
    if (along >= 1.0) {
        return OnSide(1.0, p - j);
    }
    return OnSide(along, across(p - i, e, length_squared));
}

// The point of the triangle a-b-c closest to p.
fn closest_on_triangle(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> OnTriangle {
    let ab = b - a;
    let ac = c - a;
    let n = cross(ab, ac);
    let area_squared = dot(n, n);
    let ap = p - a;
    if (area_squared > 0.0) {
        let v = dot(cross(ap, ac), n) / area_squared;
        let w = dot(cross(ab, ap), n) / area_squared;
        let u = 1.0 - v - w;
        if (min(u, min(v, w)) >= 0.0) {
            return OnTriangle(n * (dot(ap, n) / area_squared), vec3<f32>(u, v, w));
        }
    }
    var found = OnTriangle(ap, vec3<f32>(1.0, 0.0, 0.0));
    var best = dot(ap, ap);
    var side = on_side(p, a, b);
    if (side.along >= 0.0 && dot(side.offset, side.offset) < best) {
        best = dot(side.offset, side.offset);
        found = OnTriangle(side.offset, vec3<f32>(1.0 - side.along, side.along, 0.0));
    }
    side = on_side(p, b, c);
    if (side.along >= 0.0 && dot(side.offset, side.offset) < best) {
        best = dot(side.offset, side.offset);
        found = OnTriangle(side.offset, vec3<f32>(0.0, 1.0 - side.along, side.along));
    }
    side = on_side(p, c, a);
    if (side.along >= 0.0 && dot(side.offset, side.offset) < best) {
        found = OnTriangle(side.offset, vec3<f32>(side.along, 0.0, 1.0 - side.along));
    }
    return found;
}

// Where the edges p-q and c-d come closest: how far along p-q, then how far along c-d, each from 0 to 1. An edge
// whose squared length is no more than `point_size` counts as a point.
fn closest_between_edges(p: vec3<f32>, q: vec3<f32>, c: vec3<f32>, d: vec3<f32>, point_size: f32) -> vec2<f32> {
    let u = q - p;
    let v = d - c;
    let r = p - c;
    let a = dot(u, u);
    let e = dot(v, v);
    let f = dot(v, r);
    let along = dot(u, r);
    if (a <= point_size) {
        return vec2<f32>(0.0, select(0.0, clamp(f / e, 0.0, 1.0), e > point_size));
    }
    if (e <= point_size) {
        return vec2<f32>(clamp(-along / a, 0.0, 1.0), 0.0);
    }
    let b = dot(u, v);
    // The processor works this out as (b f - along e) / (a e - b b). Between edges that are nearly parallel both of
    // those all but cancel, which 32-bit floats cannot afford: the same two numbers as products of crosses keep
    // their digits, so that such a pair is shared among its four vertices as the processor shares it.
    let normal = cross(u, v);
    let denominator = dot(normal, normal);
    var s = select(0.0, clamp(-dot(normal, cross(r, v)) / denominator, 0.0, 1.0), denominator > 0.0);
    var t = (b * s + f) / e;
    if (t < 0.0) {
        t = 0.0;
        s = clamp(-along / a, 0.0, 1.0);
    } else if (t > 1.0) {
        t = 1.0;
        s = clamp((b - along) / a, 0.0, 1.0);
    }
    return vec2<f32>(s, t);
}

// The way from the point of the edge c-d that is closest to the edge p-q, to the point of p-q that is closest to
// c-d, given how far `along` each edge those points lie, as `closest_between_edges` found. Worked out by itself, as
// for a triangle: where both points lie within their edges the way is square to both edges, where one lies at an
// end it is square to the other edge, and where both lie at ends it is the way between those ends.
fn edges_apart(p: vec3<f32>, q: vec3<f32>, c: vec3<f32>, d: vec3<f32>, along: vec2<f32>) -> vec3<f32> {
    let u = q - p;
    let v = d - c;
    let first_within = along.x > 0.0 && along.x < 1.0;
    let second_within = along.y > 0.0 && along.y < 1.0;
    let first_end = select(p, q, along.x >= 1.0);
    let second_end = select(c, d, along.y >= 1.0);
    if (first_within && second_within) {
        let normal = cross(u, v);
        return normal * (dot(p - c, normal) / dot(normal, normal));
    }
    if (second_within) {
        return across(first_end - c, v, dot(v, v));
    }
    if (first_within) {
        return -across(second_end - p, u, dot(u, u));
    }
    return first_end - second_end;
}
