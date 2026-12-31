// Adds to the gradient, which many invocations do at once. The order they get there in differs from run to run, and with
// it the last bits of the sum. The GPU adds floats atomically, as in the NeDO reference.
alias Sum = atomic<f32>;

fn add(at: u32, value: f32) {
    atomicAdd(&gradient[at], value);
}
