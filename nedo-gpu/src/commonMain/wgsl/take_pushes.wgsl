// The pushes on a vertex that sum_in_steps.wgsl added up in `pushed`, which are zero after.
fn take_pushes(v: u32) -> vec3<f32> {
    let i = 6u * v;
    let left = vec3<i32>(pushed[i], pushed[i + 2u], pushed[i + 4u]);
    let lots = vec3<i32>(pushed[i + 1u], pushed[i + 3u], pushed[i + 5u]);
    for (var number = 0u; number < 6u; number++) {
        pushed[i + number] = 0;
    }
    return force_of(left, lots);
}
