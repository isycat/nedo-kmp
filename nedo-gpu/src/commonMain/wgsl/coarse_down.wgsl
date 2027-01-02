// What each middle of the coarser cloth (CoarseLevel) is told of the full one: the sum of the forces on the vertices that go with it, or with MEAN the mean
// of their moves.
@group(0) @binding(1) var<storage, read> starts: array<u32>;
// Which vertex, and the bits of how much it goes with this middle.
@group(0) @binding(2) var<storage, read> parts: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> full: array<f32>;
@group(0) @binding(4) var<storage, read_write> coarse: array<f32>;

@compute @workgroup_size(64)
fn coarse_down(@builtin(global_invocation_id) id: vec3<u32>) {
    let middle = id.x;
    if (middle >= scene.cloth) {
        return;
    }
    var sum = vec3<f32>();
    var all = 0.0;
    for (var i = starts[middle]; i < starts[middle + 1u]; i++) {
        let v = 3u * parts[i].x;
        let share = bitcast<f32>(parts[i].y);
        sum += share * vec3<f32>(full[v], full[v + 1u], full[v + 2u]);
        all += share;
    }
    if (MEAN) {
        sum /= max(all, 1e-9);
    }
    coarse[3u * middle] = sum.x;
    coarse[3u * middle + 1u] = sum.y;
    coarse[3u * middle + 2u] = sum.z;
}
