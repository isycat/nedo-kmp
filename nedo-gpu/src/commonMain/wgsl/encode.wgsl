// Each vertex's nine numbers through the encoder and its first normalisation. See network.wgsl and features.wgsl.
@group(0) @binding(6) var<storage, read> weights: array<vec4<real>>;
@group(0) @binding(7) var<storage, read> numbers: array<vec4<f32>>;
// Every vertex's state as encoded, and from STATES on the same normalised.
@group(0) @binding(8) var<storage, read_write> states: array<vec4<real>>;

@compute @workgroup_size(LANES)
fn encode(@builtin(workgroup_id) group: vec3<u32>, me: Lane) {
    let lane = me.index;
    begin(me);
    let first = tile_of(group);
    if (lane < TILE) {
        let numbers_seen = seen(first + lane);
        normed[place(lane, 0u)] = vec4<real>(numbers_seen[0]);
        normed[place(lane, 1u)] = vec4<real>(numbers_seen[1]);
        normed[place(lane, 2u)] = vec4<real>(numbers_seen[2]);
        // Matrix cores read sixteen numbers.
        normed[place(lane, 3u)] = vec4<real>();
    }
    workgroupBarrier();
    encoder_first(lane);
    workgroupBarrier();
    encoder_second(lane);
    workgroupBarrier();
    measure(lane);
    workgroupBarrier();
    for (var a = 0u; a < VERTICES; a++) {
        let by = gauge(lane / ACROSS * VERTICES + a);
        for (var b = 0u; b < BLOCKS; b++) {
            let k = a * BLOCKS + b;
            let x = kept[k];
            let i = quarter_of(lane, k);
            let at = (first + vertex_of(lane, k)) * QUARTER + i;
            states[at] = vec4<real>(x);
            states[STATES + at] = vec4<real>(normal(x, by, numbers[NORM1_SCALE + i], numbers[NORM1_SHIFT + i]));
        }
    }
}
