// The cloth's own forces: each triangle's pull on its three corners, from how far it is stretched out of its rest shape,
// and each hinge's on its four vertices, from the fold angle between its two triangles. One pass over both, as
// `elasticity_gradient` of `nedo/energy/kernels.py` of the NeDO reference (Apache 2.0, see third-party/nedo): a
// Neo-Hookean membrane and the hinge angle energy.
//
// Whether all corners are held where they are told to go, so that no pull on them is asked for, is up to `are_led`: see led.wgsl.
//
// Where the pulls go is up to `give`: see give_now.wgsl and give_later.wgsl.
@group(0) @binding(1) var<storage, read> spots: array<vec4<i32>>;
// Three vertices per triangle, then four per hinge: the two that face each other across the edge, then the edge's two.
@group(0) @binding(2) var<storage, read> corners_of: array<u32>;
// Seven numbers per triangle: the inverse of its rest edge matrix by rows, its rest area, its shear stiffness and its
// area stiffness plus its shear stiffness. Then two per hinge: its bending stiffness times its rest length, and the
// angle at which it is relaxed.
@group(0) @binding(3) var<storage, read> rest: array<f32>;

// The squared area ratio below which a triangle counts as collapsed.
const COLLAPSED: f32 = 1e-20;
// The length below which a hinge has no defined angle, as in the reference.
const DEGENERATE: f32 = 1e-6;

fn stretch(f: u32) {
    let first = 3u * f;
    let ids = vec3<u32>(corners_of[first], corners_of[first + 1u], corners_of[first + 2u]);
    if (are_led(vec4<u32>(ids, ids.z))) {
        return;
    }
    let xi = spots[ids.x];
    let a = between(xi, spots[ids.y]);
    let b = between(xi, spots[ids.z]);
    let d00 = rest[7u * f];
    let d01 = rest[7u * f + 1u];
    let d10 = rest[7u * f + 2u];
    let d11 = rest[7u * f + 3u];
    let area = rest[7u * f + 4u];
    let mu = rest[7u * f + 5u];
    let bulk = rest[7u * f + 6u];
    // The two columns of the deformation gradient.
    let f0 = a * d00 + b * d10;
    let f1 = a * d01 + b * d11;
    let c = cross(f0, f1);
    let determinant = dot(c, c);
    // The area ratio is held above 1e-10, and the energy continues as a straight line in the determinant below.
    let ratio = sqrt(max(determinant, COLLAPSED));
    let slope = (bulk * (1e-10 - 1.0) - mu) / 2e-10;
    let derivative = select((bulk * (ratio - 1.0) - mu) / (2.0 * ratio), slope, determinant < COLLAPSED);
    let p0 = area * (mu * f0 + 2.0 * derivative * cross(f1, c));
    let p1 = area * (mu * f1 + 2.0 * derivative * cross(c, f0));
    let g1 = p0 * d00 + p1 * d01;
    let g2 = p0 * d10 + p1 * d11;
    give(first, ids.x, -(g1 + g2));
    give(first + 1u, ids.y, g1);
    give(first + 2u, ids.z, g2);
}

fn bend(h: u32) {
    let first = 3u * scene.faces + 4u * h;
    let at = 7u * scene.faces + 2u * h;
    let ids = vec4<u32>(corners_of[first], corners_of[first + 1u], corners_of[first + 2u], corners_of[first + 3u]);
    if (are_led(ids)) {
        return;
    }
    let x0 = spots[ids.x];
    let x1 = spots[ids.y];
    let x2 = spots[ids.z];
    let x3 = spots[ids.w];
    let a = between(x0, x2);
    let b = between(x0, x3);
    let c = between(x1, x3);
    let d = between(x1, x2);
    let e = between(x2, x3);
    // The normals of the two triangles, not yet of unit length.
    var n1 = cross(a, b);
    var n2 = cross(c, d);
    let al = length(n1);
    let bl = length(n2);
    let el = length(e);
    if (al < DEGENERATE || bl < DEGENERATE || el < DEGENERATE) {
        give(first, ids.x, vec3<f32>());
        give(first + 1u, ids.y, vec3<f32>());
        give(first + 2u, ids.z, vec3<f32>());
        give(first + 3u, ids.w, vec3<f32>());
        return;
    }
    n1 /= al;
    n2 /= bl;
    let t = e / el;
    let turn = cross(n1, n2);
    let cosine = dot(n1, n2);
    let sine = dot(t, turn);
    let angle = atan2(sine, cosine) - rest[at + 1u];
    let scale = rest[at] * angle / (cosine * cosine + sine * sine);
    let dc = -sine * scale;
    let ds = cosine * scale;
    // Derivatives by each unit vector, with the part along it removed and divided by its length.
    var u = dc * n2 + ds * cross(n2, t);
    let g1 = (u - n1 * dot(n1, u)) / al;
    u = dc * n1 + ds * cross(t, n1);
    let g2 = (u - n2 * dot(n2, u)) / bl;
    u = ds * turn;
    let ge = (u - t * dot(t, u)) / el;
    let ga = cross(b, g1);
    let gb = cross(g1, a);
    let gc = cross(d, g2);
    let gd = cross(g2, c);
    give(first, ids.x, -(ga + gb));
    give(first + 1u, ids.y, -(gc + gd));
    give(first + 2u, ids.z, ga + gd - ge);
    give(first + 3u, ids.w, gb + gc + ge);
}

@compute @workgroup_size(64)
fn elastic(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < scene.faces) {
        stretch(id.x);
    } else if (id.x < scene.faces + scene.hinges) {
        bend(id.x - scene.faces);
    }
}
