// Small functions the library's programs share. This text goes in front of a program's own.

// More turns than any loop takes. Chrome gives every loop a counter of 64 bits that ends it some day, unless it runs from
// one constant to another in steps of one. So the busiest loops here do that, up to MANY, and break off where they end.
const MANY: u32 = 0xffffffffu;

// The smallest normal 32-bit float, which the NeDO reference divides by instead of zero.
const TINY: f32 = 1.17549435e-38;

// tanh, safe for any argument: past 20 it is 1 to the last bit, and some GPUs overflow far beyond that.
fn safe_tanh(x: f32) -> f32 {
    return tanh(clamp(x, -20.0, 20.0));
}

fn soft_clip(x: f32) -> f32 {
    return 10.0 * safe_tanh(x / 10.0);
}

fn silu(x: f32) -> f32 {
    return x / (1.0 + exp(-x));
}

// The complementary error function, to a relative 1.2e-7 everywhere: the Chebyshev fit of Numerical Recipes (erfcc).
fn erfc(x: f32) -> f32 {
    let z = abs(x);
    let t = 1.0 / (1.0 + 0.5 * z);
    let series = -1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807
        + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))));
    let value = t * exp(-z * z + series);
    return select(2.0 - value, value, x >= 0.0);
}

// x times the normal distribution's share below x.
fn gelu(x: f32) -> f32 {
    return 0.5 * x * erfc(-x * 0.70710678);
}

// A position, kept as a whole number of grid cells along each axis and what is left over. A 32-bit float knows a
// coordinate near 1 m to a tenth of a micrometre, which is too coarse for the strain of a small triangle or the slide
// of a contact. Kept this way, the way between two nearby points is known to a few nanometres, wherever they are.
//
// Buffers of positions hold six whole numbers per point: its three cells, then the bits of its three remainders.
struct Point {
    cell: vec3<i32>,
    rest: vec3<f32>,
}

// The width of a grid cell, m: 2^-7, so that a cell times a whole number is exact.
const GRID: f32 = 0.0078125;

// The way from a to b.
fn way(a: Point, b: Point) -> vec3<f32> {
    return GRID * vec3<f32>(b.cell - a.cell) + (b.rest - a.rest);
}

// Where a point is, as plain coordinates: good for choosing a grid cell, too coarse for distances.
fn coordinates(a: Point) -> vec3<f32> {
    return GRID * vec3<f32>(a.cell) + a.rest;
}

// The same place with as little left over as possible.
fn settled(a: Point) -> Point {
    let hop = vec3<i32>(round(a.rest / GRID));
    return Point(a.cell + hop, a.rest - GRID * vec3<f32>(hop));
}

// Workgroups along x. A GPU takes 65,535 along one axis, so past that many they go on along y.
const ROW: u32 = 32768u;

// The number of an invocation in a pass of 64 to a workgroup, counted through the rows of workgroups.
fn numbered(id: vec3<u32>) -> u32 {
    return id.y * ROW * 64u + id.x;
}
