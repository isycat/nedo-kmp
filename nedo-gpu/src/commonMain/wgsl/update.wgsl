// The rest of the network: each vertex hears the mean of its neighbours' normalised states, works on it in the block's
// two layer pairs, and reads out its raw direction. The tile's sum of the states goes to the step scale's head. See
// pool_now.wgsl and network.wgsl.
@group(0) @binding(1) var<storage, read> graph_start: array<u32>;
@group(0) @binding(2) var<storage, read> graph_items: array<u32>;
@group(0) @binding(3) var<storage, read> states: array<vec4<real>>;
@group(0) @binding(4) var<storage, read> weights: array<vec4<real>>;
@group(0) @binding(5) var<storage, read> numbers: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> raw: array<f32>;

// Normalises an invocation's slots of `kept` into `normed`, with the scale and the shift that start at these numbers.
fn normalise(lane: u32, scale: u32, shift: u32) {
    measure(lane);
    workgroupBarrier();
    for (var a = 0u; a < VERTICES; a++) {
        let by = gauge(lane / ACROSS * VERTICES + a);
        for (var b = 0u; b < BLOCKS; b++) {
            let k = a * BLOCKS + b;
            let i = quarter_of(lane, k);
            normed[place(vertex_of(lane, k), i)] = vec4<real>(normal(kept[k], by, numbers[scale + i], numbers[shift + i]));
        }
    }
    workgroupBarrier();
}

@compute @workgroup_size(LANES)
fn update(@builtin(workgroup_id) group: vec3<u32>, me: Lane) {
    let lane = me.index;
    begin(me);
    let first = tile_of(group);
    hear(first, lane);
    for (var k = 0u; k < SLOTS; k++) {
        let v = vertex_of(lane, k);
        let i = quarter_of(lane, k);
        normed[place(v, i)] = vec4<real>(heard[k]);
        kept[k] = vec4<f32>(states[(first + v) * QUARTER + i]);
    }
    workgroupBarrier();
    projection(lane);
    enter_middle(lane);
    for (var k = 0u; k < SLOTS; k++) {
        kept[k] += numbers[NARROW_BIAS + quarter_of(lane, k)];
    }
    middle(lane);
    normalise(lane, NORM3_SCALE, NORM3_SHIFT);
    if (lane < QUARTER) {
        var total = vec4<f32>();
        for (var v = 0u; v < min(TILE, scene.cloth - min(first, scene.cloth)); v++) {
            total += vec4<f32>(normed[place(v, lane)]);
        }
        pool(total, first / TILE, lane);
    }
    head_first(lane);
    workgroupBarrier();
    if (lane < TILE && first + lane < scene.cloth) {
        var direction = numbers[HEAD2_BIAS].xyz;
        for (var i = 0u; i < QUARTER; i++) {
            let x = inner_at(lane, i);
            let k = HEAD2_WEIGHT + 4u * i;
            direction += vec4<f32>(weights[k]).xyz * x.x + vec4<f32>(weights[k + 1u]).xyz * x.y +
                vec4<f32>(weights[k + 2u]).xyz * x.z + vec4<f32>(weights[k + 3u]).xyz * x.w;
        }
        let at = 3u * (first + lane);
        raw[at] = direction.x;
        raw[at + 1u] = direction.y;
        raw[at + 2u] = direction.z;
    }
}
