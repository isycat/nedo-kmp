// Doubles every number of a list. The library's first compute pass: it proves a device, its buffers, a pass and a
// read back work on a platform before the solver's passes run there.
@group(0) @binding(0) var<storage, read> source: array<f32>;
@group(0) @binding(1) var<storage, read_write> target_: array<f32>;

@compute @workgroup_size(64)
fn double(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&source)) {
        target_[id.x] = 2.0 * source[id.x];
    }
}
