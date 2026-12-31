// The learned optimizer scales gradients by their root mean square over the free vertices. Each workgroup leaves its part of
// what that takes, as `fused_reduce` of the NeDO reference does (`nedo/nn/fused.py`, Apache 2.0, see third-party/nedo), and
// the encoder adds the few parts up wherever it needs them: see features.wgsl.
//
// The first workgroup also readies the state for this proposal: it holds the step scale to the longest move truncation
// lets a vertex make, as the solver does after each move, notes it as the scale this proposal starts from, and empties
// the sum of the network's states. See state.wgsl for what lies where.
@group(0) @binding(1) var<storage, read> gradient: array<f32>;
@group(0) @binding(2) var<storage, read> pinned: array<u32>;
@group(0) @binding(3) var<storage, read_write> state: array<f32>;

const LANES: u32 = 64u;
// For each lane the largest gradient component, how many of its vertices are free and the sum of squares.
var<workgroup> shares: array<vec3<f32>, LANES>;

fn both(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(max(a.x, b.x), a.yz + b.yz);
}

@compute @workgroup_size(LANES)
fn describe(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    var mine = vec3<f32>();
    for (var v = id.x * scene.run; v < min((id.x + 1u) * scene.run, scene.cloth); v++) {
        if (pinned[v] == 0u) {
            let g = vec3<f32>(gradient[3u * v], gradient[3u * v + 1u], gradient[3u * v + 2u]);
            let a = abs(g);
            mine = both(mine, vec3<f32>(max(a.x, max(a.y, a.z)), 1.0, dot(g, g)));
        }
    }
    if (id.x < 3u) {
        let scale = min(state[id.x], scene.log_reach);
        state[id.x] = scale;
        state[STARTED + id.x] = scale;
    }
    for (var i = id.x; i < WIDTH && id.x < LANES; i += LANES) {
        state[POOLED + i] = 0.0;
    }
    shares[lane] = mine;
    workgroupBarrier();
    // Eight lanes add eight shares each, and the first adds up what they came to.
    if (lane < 8u) {
        for (var other = lane + 8u; other < LANES; other += 8u) {
            mine = both(mine, shares[other]);
        }
        shares[lane] = mine;
    }
    workgroupBarrier();
    if (lane == 0u) {
        for (var other = 1u; other < 8u; other++) {
            mine = both(mine, shares[other]);
        }
        let at = PARTS + 4u * (id.x / LANES);
        state[at] = mine.x;
        state[at + 1u] = mine.y;
        state[at + 2u] = mine.z;
    }
}
