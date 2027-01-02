// The step of every vertex that a proposal on the coarser cloth asks for, between those of the middles it goes with (CoarseLevel). The next proposal on the
// full cloth is to know these forces as the last ones.
@group(0) @binding(1) var<storage, read> middles: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> coarse: array<f32>;
@group(0) @binding(3) var<storage, read> gradient: array<f32>;
@group(0) @binding(4) var<storage, read_write> update: array<f32>;
@group(0) @binding(5) var<storage, read_write> last_gradient: array<f32>;

@compute @workgroup_size(64)
fn coarse_up(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= scene.cloth) {
        return;
    }
    var sum = vec3<f32>();
    for (var i = MOST * v; i < MOST * (v + 1u); i++) {
        let middle = 3u * middles[i].x;
        sum += bitcast<f32>(middles[i].y) * vec3<f32>(coarse[middle], coarse[middle + 1u], coarse[middle + 2u]);
    }
    for (var axis = 0u; axis < 3u; axis++) {
        update[3u * v + axis] = sum[axis];
        last_gradient[3u * v + axis] = gradient[3u * v + axis];
    }
}
