// The learned optimizer's network, but for the head that sets the step scale. A workgroup works on a tile of TILE
// vertices at once: each trained number it reads is used for several of them. Two programs keep what one layer hands the
// next in the workgroup's own memory (encode.wgsl, update.wgsl), as the fused kernels of the NeDO reference keep it in
// registers (`nedo/nn/fused.py`, Apache 2.0, see third-party/nedo).
//
// A program that starts with this text has `real`, the kind of number the weights and the states are kept in: 16-bit
// floats where the GPU has them, and 32-bit floats elsewhere. It has the layers too, one function each, written out by
// `LayerCode`. How `Tiling` shares the work out decides the rest. Every invocation makes the same SLOTS of the tile's
// quarters in each layer: BLOCKS quarters for each of VERTICES vertices. ACROSS invocations next to each other have the
// same vertices, and in each slot quarters next to each other, so that together they read and write whole runs of a state.
// Where each wrote eight bytes far from all others', the encoder took four times as long as the NeDO reference's on an
// NVIDIA L4: its memory takes 32 bytes at a time, and has to read what a write leaves out of them.

const SLOTS: u32 = BLOCKS * VERTICES;
const ACROSS: u32 = QUARTER / BLOCKS;
// The state of an invocation's own vertices and quarters as it grows.
var<private> kept: array<vec4<f32>, SLOTS>;
// For each vertex what each invocation's part of its state sums up to, and the sum of that part's squares.
var<workgroup> parts: array<vec2<f32>, TILE * ACROSS>;

// The tile's vertex that an invocation's slot k belongs to.
fn vertex_of(lane: u32, k: u32) -> u32 {
    return lane / ACROSS * VERTICES + k / BLOCKS;
}

// Which quarter of that vertex's state it is.
fn quarter_of(lane: u32, k: u32) -> u32 {
    return k % BLOCKS * ACROSS + lane % ACROSS;
}

fn silu4(x: vec4<f32>) -> vec4<f32> {
    return x / (vec4<f32>(1.0) + exp(-x));
}

// GELU by the same fit as `erfc` in math.wgsl, four at a time.
fn gelu4(x: vec4<f32>) -> vec4<f32> {
    let z = abs(x) * 0.70710678;
    let t = 1.0 / (1.0 + 0.5 * z);
    let series = -1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807
        + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))));
    let value = t * exp(-z * z + series);
    return 0.5 * x * select(2.0 - value, value, x <= vec4<f32>());
}

// The first vertex of the tile a workgroup works on.
fn tile_of(group: vec3<u32>) -> u32 {
    return (group.y * ROW + group.x) * TILE;
}

// What layer normalisation takes away from a vertex's state and multiplies it by, to give it zero mean and unit
// variance.
struct Gauge {
    mean: f32,
    gain: f32,
}

// Adds up an invocation's part of its vertices' states. A barrier must follow before `gauge`.
fn measure(lane: u32) {
    for (var a = 0u; a < VERTICES; a++) {
        var total = vec4<f32>();
        var squares = 0.0;
        for (var b = 0u; b < BLOCKS; b++) {
            let x = kept[a * BLOCKS + b];
            total += x;
            squares += dot(x, x);
        }
        parts[(lane / ACROSS * VERTICES + a) * ACROSS + lane % ACROSS] = vec2<f32>(dot(total, vec4<f32>(1.0)), squares);
    }
}

// What the parts of vertex v of the tile come to.
fn gauge(v: u32) -> Gauge {
    var sum = vec2<f32>();
    for (var part = 0u; part < ACROSS; part++) {
        sum += parts[v * ACROSS + part];
    }
    sum /= f32(WIDTH);
    return Gauge(sum.x, 1.0 / sqrt(max(sum.y - sum.x * sum.x, 0.0) + 1e-5));
}

// Part i of a state after layer normalisation, with its trained scale and shift.
fn normal(x: vec4<f32>, by: Gauge, scale: vec4<f32>, shift: vec4<f32>) -> vec4<f32> {
    return (x - by.mean) * by.gain * scale + shift;
}
