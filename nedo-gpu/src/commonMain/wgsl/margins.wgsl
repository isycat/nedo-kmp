// How much the box of a primitive is grown before two of them are compared, so that a pair whose boxes stay apart needs no
// dividing plane: as `_expand_box` of the NeDO reference's `nedo/collision/dat.py`.

// Room for the least share of the gap a dividing plane keeps on each side: 1 / (1 - 0.05), rounded up as in the reference.
const SLACK: f32 = 1.0 / 0.94;
// A box is grown by this many margins, this share of its size and this share of its coordinates.
const BOX_MARGINS: f32 = 24.0;
const BOX_EXTENT: f32 = 0.01;
const BOX_REACH: f32 = 1e-5;

// The least margin primitives are kept apart by, m.
const LEAST_MARGIN: f32 = 1e-6;
// The spacing of 32-bit floats near one, and how many such spacings the margin never falls below.
const FLOAT_SPACING: f32 = 1.1920929e-7;
const SPACINGS: f32 = 4.0;

// The margin, m, that primitives with coordinates up to `reach` are kept apart by.
fn margin_at(reach: f32) -> f32 {
    return max(LEAST_MARGIN, SPACINGS * FLOAT_SPACING * reach);
}

// The largest coordinate of a point, and never less than one.
fn reach_of(p: vec3<f32>) -> f32 {
    return max(1.0, max(abs(p.x), max(abs(p.y), abs(p.z))));
}

// What goes with a box: whether its primitive moves, and whether a corner of it was searched for again since all were, which the
// pairs of the last search for all are then not to be trusted about. See sift.wgsl.
const MOVES: u32 = 1u;
const IS_AGAIN: u32 = 2u;

fn told_of(does_move: bool, again: bool) -> u32 {
    return select(0u, MOVES, does_move) | select(0u, IS_AGAIN, again);
}
