// As sum.wgsl, where the GPU has no atomic addition of floats but a program can use enough buffers: in whole numbers, in a
// buffer of their own that alone.wgsl adds to the gradient after. See pushed.wgsl.
alias Sum = atomic<i32>;

fn add(at: u32, value: f32) {
    atomicAdd(&gradient[at], i32(round(value / step_of_push())));
}
