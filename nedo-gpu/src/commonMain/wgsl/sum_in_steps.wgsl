// As sum.wgsl, but in whole numbers, whose sum is the same to the last bit whichever is added first: where the GPU has no atomic
// addition of floats, or where a run is to repeat exactly. The sums are kept in a buffer of their own that alone.wgsl or
// settle.wgsl adds to the gradient after. Each is two numbers, lots and what is left over: see step_of_push.wgsl.
alias Sum = atomic<i32>;

fn add(at: u32, value: f32) {
    let steps = value / step_of_push();
    let lots = round(steps / LOT);
    atomicAdd(&gradient[2u * at], i32(round(steps - lots * LOT)));
    if (lots != 0.0) {
        atomicAdd(&gradient[2u * at + 1u], i32(lots));
    }
}
