// The end of a proposal where there are no matrix cores: the step scale moves, and each vertex's raw direction is squashed and
// scaled by it. The mean of all the states the network ended with goes through the scale head. Every workgroup works that
// out for its own vertices, as `fused_finish` of the NeDO reference does (`nedo/nn/fused.py`, Apache 2.0, see
// third-party/nedo), and the first keeps it. The optimizer also remembers this gradient and this step for its next
// proposal, a pinned vertex's too: features.wgsl does not look at those. Where the step goes is up to `propose`: see
// stride_out.wgsl and aim_now.wgsl.
@group(0) @binding(1) var<storage, read> raw: array<f32>;
@group(0) @binding(2) var<storage, read> gradient: array<f32>;
@group(0) @binding(3) var<storage, read> numbers: array<f32>;
// See state.wgsl.
@group(0) @binding(4) var<storage, read_write> state: array<f32>;
@group(0) @binding(5) var<storage, read_write> last_gradient: array<f32>;
// While its second number is not zero nothing moves, and the optimizer's memory stays as it is.
@group(0) @binding(6) var<storage, read> control: array<u32>;

// More than one workgroup has to work the head out, so there had better be few of them.
const LANES: u32 = 256u;
var<workgroup> made: array<f32, WIDTH>;
var<workgroup> scale: array<f32, 3>;

@compute @workgroup_size(LANES)
fn finish_proposal(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let remembers = control[1] == 0u;
    let unit = pool_unit() * f32(scene.cloth);
    for (var o = lane; o < WIDTH; o += LANES) {
        var sum = numbers[SCALE0_BIAS + o];
        for (var i = 0u; i < WIDTH; i++) {
            sum += numbers[SCALE0_WEIGHT + o * WIDTH + i] * (f32(bitcast<i32>(state[POOLED + i])) / unit);
        }
        made[o] = silu(sum);
    }
    workgroupBarrier();
    if (lane < 3u) {
        var sum = numbers[SCALE2_BIAS + lane];
        for (var i = 0u; i < WIDTH; i++) {
            sum += numbers[SCALE2_WEIGHT + lane * WIDTH + i] * made[i];
        }
        let change = 2.0 * safe_tanh(sum / 2.0) - 1.0;
        let next = max(state[STARTED + lane] + change, MIN_LOG_SCALE);
        scale[lane] = exp(next);
        if (id.x < LANES && remembers) {
            state[lane] = next;
        }
    }
    workgroupBarrier();
    let v = id.x;
    if (v >= scene.cloth) {
        return;
    }
    var stride = vec3<f32>();
    for (var axis = 0u; axis < 3u; axis++) {
        let i = 3u * v + axis;
        stride[axis] = scale[axis] * safe_tanh(raw[i]);
        if (remembers) {
            last_gradient[i] = gradient[i];
        }
    }
    propose(v, stride, remembers);
}
