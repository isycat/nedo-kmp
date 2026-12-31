// How a tile adds the sum of its states to those of all others where there are no matrix cores: in one place, as the NeDO
// reference's fused update does. WebGPU adds only whole numbers atomically, so the sums are kept in fixed point. No number of
// a normalised state is over LARGEST_STATE, so none of the sums can run over, and what rounding a tile's part loses of the
// mean is less than a 32-bit float would. Elsewhere pool_later.wgsl keeps the sums of all tiles apart.
@group(0) @binding(7) var<storage, read_write> state: array<atomic<i32>>;

// Adds a tile's sum of four numbers of its states.
fn pool(total: vec4<f32>, tile: u32, quarter: u32) {
    let whole = vec4<i32>(round(total * pool_unit()));
    for (var i = 0u; i < 4u; i++) {
        atomicAdd(&state[POOLED + 4u * quarter + i], whole[i]);
    }
}
