// What alone.wgsl adds a vertex's own part to where the GPU adds floats atomically: nothing, since elastic.wgsl follows it.
@group(0) @binding(3) var<storage, read> mass: array<f32>;

fn mass_of(v: u32) -> f32 {
    return mass[v];
}

fn pulls_on(v: u32) -> vec3<f32> {
    return vec3<f32>();
}
