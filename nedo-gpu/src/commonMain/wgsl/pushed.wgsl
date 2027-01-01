// The pushes between pairs that push.wgsl added up in whole numbers before alone.wgsl, which takes them and leaves zeros for
// the next time. See sum_in_steps.wgsl.
@group(0) @binding(9) var<storage, read_write> pushed: array<i32>;

fn pushes_on(v: u32) -> vec3<f32> {
    return take_pushes(v);
}
