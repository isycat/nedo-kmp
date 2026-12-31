// The pushes between pairs that push.wgsl added up in whole numbers before alone.wgsl, which takes them and leaves zeros for
// the next time. See sum_in_steps.wgsl.
@group(0) @binding(9) var<storage, read_write> pushed: array<i32>;

fn pushes_on(v: u32) -> vec3<f32> {
    let i = 3u * v;
    let sum = vec3<i32>(pushed[i], pushed[i + 1u], pushed[i + 2u]);
    pushed[i] = 0;
    pushed[i + 1u] = 0;
    pushed[i + 2u] = 0;
    return vec3<f32>(sum) * step_of_push();
}
