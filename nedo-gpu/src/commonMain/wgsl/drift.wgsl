// What is known of all vertices together while pairs are sifted, in `control` from CONTROL_TOUCH on for the pairs that
// touch and from CONTROL_MOVE on for a move. All of it only ever grows until it is set back to zero.
//
// Lengths are in whole units of 2^-30 m, rounded up. First how far any vertex has gone since the last search beyond its extra
// room, or for a move, how far it will have gone once that is made. Then how far any has gone along x, y and z, and along
// each the other way.
const DRIFTS: u32 = 7u;
// The longest move any vertex is wanted to make, and the largest coordinate of any vertex, in whole metres.
const LONGEST: u32 = 7u;
const FURTHEST: u32 = 8u;
// How many pairs of a vertex and a triangle, and of edges, sift.wgsl left. The next sifting for the same sets them back.
const NEAR_VERTEX_PAIRS: u32 = 9u;
const NEAR_EDGE_PAIRS: u32 = 10u;

// The bit of a sifted pair's first number that says the pair may meet during the move. One without it may only touch after it.
const MAY_MEET: u32 = 0x80000000u;

const FINE: f32 = 1073741824.0;

fn finely(length: f32) -> u32 {
    return u32(ceil(clamp(length, 0.0, 1.0) * FINE));
}

// The distance within which any pair pushes apart, m.
fn touch_radius() -> f32 {
    return select(scene.cloth_radius, max(scene.cloth_radius, scene.body_radius), scene.all_faces > scene.faces);
}
