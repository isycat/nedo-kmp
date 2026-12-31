// Moves the step scale: the mean of all the states the network ended with, added up from what each tile of vertices
// came to, goes through the scale head. One workgroup shares the work, and `sum_up` starts it: see
// pool_whole.wgsl and pool_shares.wgsl.
@group(0) @binding(2) var<storage, read> numbers: array<f32>;
@group(0) @binding(3) var<storage, read_write> state: array<f32>;
// While its second number is not zero nothing moves, and the optimizer's memory stays as it is.
@group(0) @binding(4) var<storage, read> control: array<u32>;

var<workgroup> held: array<f32, WIDTH>;
var<workgroup> made: array<f32, WIDTH>;

@compute @workgroup_size(192)
fn pool_total(@builtin(local_invocation_index) lane: u32) {
    sum_up(lane);
    workgroupBarrier();
    for (var o = lane; o < WIDTH; o += 192u) {
        var sum = numbers[SCALE0_BIAS + o];
        for (var i = 0u; i < WIDTH; i++) {
            sum += numbers[SCALE0_WEIGHT + o * WIDTH + i] * held[i] / f32(scene.cloth);
        }
        made[o] = silu(sum);
    }
    workgroupBarrier();
    if (lane < 3u && control[1] == 0u) {
        var sum = numbers[SCALE2_BIAS + lane];
        for (var i = 0u; i < WIDTH; i++) {
            sum += numbers[SCALE2_WEIGHT + lane * WIDTH + i] * made[i];
        }
        let change = 2.0 * safe_tanh(sum / 2.0) - 1.0;
        state[lane] = max(state[lane] + change, MIN_LOG_SCALE);
    }
}
