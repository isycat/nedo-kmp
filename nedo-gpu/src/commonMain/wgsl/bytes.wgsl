// The block's wide middle in whole numbers of eight bits, of which a GPU multiplies and adds up four at a time: most of the
// network's work is there. Browsers have this where they have no matrix cores. `ByteLayer` says how the weights were
// rounded, and `SharedLayers` writes `widen` and `narrow` out. What goes into a layer is rounded here: every vertex has a
// unit of its own for it, so that the largest of its numbers comes to 127.
//
// `narrow` ends in the state, and what a weight of one byte loses there would push all vertices one way, step after step:
// where cloth falls or hangs their states are much alike. So its weights have a second, low byte, which is multiplied with
// the mean of an invocation's vertices only. All of them together then get what 16 bits give them, for a quarter more work.
@group(0) @binding(8) var<storage, read> bytes: array<vec4<u32>, BYTES>;

// What the two layers read, four numbers in one, and the largest number in each invocation's part of it.
var<workgroup> into_widen: array<u32, PLACES>;
var<workgroup> into_narrow: array<u32, PLACES>;
var<workgroup> into_low: array<u32, TILE / VERTICES * MEAN_SPAN>;
var<workgroup> tops: array<f32, (TILE + TILE / VERTICES) * ACROSS>;
// The same for an invocation's own slots before it is rounded, and the units of its vertices.
var<private> exact: array<vec4<f32>, SLOTS>;
var<private> widen_units: array<f32, VERTICES>;
var<private> narrow_units: array<f32, VERTICES>;
// The mean of what an invocation's vertices give `narrow`, and its unit.
var<private> mean: array<vec4<f32>, BLOCKS>;
var<private> low_unit: f32;

// The row of `tops` for an invocation's vertex a, or for the mean of them.
fn row_of(lane: u32, a: u32) -> u32 {
    return (lane / ACROSS * VERTICES + a) * ACROSS;
}

fn mean_row(lane: u32) -> u32 {
    return (TILE + lane / ACROSS) * ACROSS;
}

fn largest(x: vec4<f32>) -> f32 {
    return max(max(x.x, x.y), max(x.z, x.w));
}

fn note_tops(lane: u32) {
    for (var a = 0u; a < VERTICES; a++) {
        var top = vec4<f32>();
        for (var b = 0u; b < BLOCKS; b++) {
            top = max(top, abs(exact[a * BLOCKS + b]));
        }
        tops[row_of(lane, a) + lane % ACROSS] = largest(top);
    }
}

fn note_mean(lane: u32) {
    var top = vec4<f32>();
    for (var b = 0u; b < BLOCKS; b++) {
        var sum = vec4<f32>();
        for (var a = 0u; a < VERTICES; a++) {
            sum += exact[a * BLOCKS + b];
        }
        mean[b] = sum / f32(VERTICES);
        top = max(top, abs(mean[b]));
    }
    tops[mean_row(lane) + lane % ACROSS] = largest(top);
}

// The unit of what a row of `tops` is about. A barrier must lie between this and what notes them.
fn unit_of(row: u32) -> f32 {
    var top = 1e-20;
    for (var part = 0u; part < ACROSS; part++) {
        top = max(top, tops[row + part]);
    }
    return top / 127.0;
}

fn in_bytes(x: vec4<f32>, units_in_one: f32) -> u32 {
    return pack4xI8(vec4<i32>(round(x * units_in_one)));
}

// GELU to a thousandth, a fraction of the unit it is rounded to next: what it takes from max(x, 0) is a polynomial up to
// 3.5 and next to nothing beyond. No exponential and no quotient, of which a GPU makes only few at a time.
fn nearly_gelu4(x: vec4<f32>) -> vec4<f32> {
    let t = min(abs(x), vec4<f32>(3.5));
    let less = t * (0.497453506 + t * (-0.376529991 + t * (-0.0663674035 + t * (0.158277637 + t * (-0.0648511252
        + t * (0.0113571101 - t * 0.000753829127))))));
    return max(x, vec4<f32>()) - less;
}

// Normalises `kept` for `middle`.
fn enter_middle(lane: u32) {
    measure(lane);
    workgroupBarrier();
    for (var a = 0u; a < VERTICES; a++) {
        let by = gauge(lane / ACROSS * VERTICES + a);
        for (var b = 0u; b < BLOCKS; b++) {
            let k = a * BLOCKS + b;
            let i = quarter_of(lane, k);
            exact[k] = normal(kept[k], by, numbers[WIDEN_SCALE + i], numbers[WIDEN_SHIFT + i]);
        }
    }
    note_tops(lane);
    workgroupBarrier();
    for (var a = 0u; a < VERTICES; a++) {
        let unit = unit_of(row_of(lane, a));
        let in_one = 1.0 / unit;
        widen_units[a] = unit;
        for (var b = 0u; b < BLOCKS; b++) {
            let k = a * BLOCKS + b;
            into_widen[place(vertex_of(lane, k), quarter_of(lane, k))] = in_bytes(exact[k], in_one);
        }
    }
    workgroupBarrier();
}

fn middle(lane: u32) {
    for (var part = 0u; part < WIDER; part++) {
        widen(lane, part);
        note_tops(lane);
        note_mean(lane);
        // All have done with the part before, too, whose numbers are written over next.
        workgroupBarrier();
        for (var a = 0u; a < VERTICES; a++) {
            let unit = unit_of(row_of(lane, a));
            let in_one = 1.0 / unit;
            narrow_units[a] = unit;
            for (var b = 0u; b < BLOCKS; b++) {
                let k = a * BLOCKS + b;
                into_narrow[place(vertex_of(lane, k), quarter_of(lane, k))] = in_bytes(exact[k], in_one);
            }
        }
        low_unit = unit_of(mean_row(lane));
        let low_in_one = 1.0 / low_unit;
        for (var b = 0u; b < BLOCKS; b++) {
            into_low[lane / ACROSS * MEAN_SPAN + quarter_of(lane, b)] = in_bytes(mean[b], low_in_one);
        }
        workgroupBarrier();
        narrow(lane, part);
    }
}

// `dot4I8Packed` by itself: naga names what goes into it once for each time it is used, so where the same four numbers are
// multiplied by several others the Metal code would not compile.
fn dotted(a: u32, b: u32) -> i32 {
    return dot4I8Packed(a, b);
}
