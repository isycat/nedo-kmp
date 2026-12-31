// The sum of each tile's states, for pool_shares.wgsl to add up.
@group(0) @binding(7) var<storage, read_write> pooled: array<vec4<f32>>;

fn pool(total: vec4<f32>, tile: u32, quarter: u32) {
    pooled[tile * QUARTER + quarter] = total;
}
