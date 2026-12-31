// The nine numbers the network sees of each vertex: its gradient, its previous gradient and its previous step.
@group(0) @binding(1) var<storage, read> gradient: array<f32>;
@group(0) @binding(2) var<storage, read> last_gradient: array<f32>;
@group(0) @binding(3) var<storage, read> last_update: array<f32>;
@group(0) @binding(4) var<storage, read> pinned: array<u32>;
@group(0) @binding(5) var<storage, read> state: array<vec4<f32>>;

// The root mean square of the free vertices' gradient, from the parts describe.wgsl has left.
fn gradient_size() -> f32 {
    var peak = 0.0;
    var free = 0.0;
    var squares = 0.0;
    for (var part = 0u; part * 64u * scene.run < scene.cloth; part++) {
        let its = state[PARTS / 4u + part];
        peak = max(peak, its.x);
        free += its.y;
        squares += its.z;
    }
    let divisor = select(1.0, peak, peak > 0.0);
    let mean = squares / (divisor * divisor) / max(3.0 * free, 1.0);
    return max(peak * sqrt(max(mean, TINY)), TINY);
}

fn three(at: u32) -> vec3<u32> {
    return vec3<u32>(at, at + 1u, at + 2u);
}

fn clipped(x: vec3<f32>) -> vec3<f32> {
    return 10.0 * tanh(clamp(x / 10.0, vec3<f32>(-20.0), vec3<f32>(20.0)));
}

// Vertex v of the cloth as the network sees it. A pinned vertex is all zeros.
fn seen(v: u32) -> array<vec4<f32>, 3> {
    var g = vec3<f32>();
    var h = vec3<f32>();
    var u = vec3<f32>();
    if (v < scene.cloth && pinned[min(v, scene.cloth - 1u)] == 0u) {
        let i = three(3u * v);
        let size = gradient_size();
        let stride = max(exp(state[STARTED / 4u].xyz), vec3<f32>(TINY));
        g = clipped(vec3<f32>(gradient[i.x], gradient[i.y], gradient[i.z]) / size);
        h = clipped(vec3<f32>(last_gradient[i.x], last_gradient[i.y], last_gradient[i.z]) / size);
        u = clipped(vec3<f32>(last_update[i.x], last_update[i.y], last_update[i.z]) / stride);
    }
    return array<vec4<f32>, 3>(vec4<f32>(g, h.x), vec4<f32>(h.yz, u.xy), vec4<f32>(u.z, 0.0, 0.0, 0.0));
}
