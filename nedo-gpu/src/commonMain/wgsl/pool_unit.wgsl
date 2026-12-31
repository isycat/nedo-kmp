// How many units of the pooled sums' fixed point make one: see pool_now.wgsl.
fn pool_unit() -> f32 {
    return 1073741824.0 / (LARGEST_STATE * f32(scene.cloth));
}
