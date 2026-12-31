// As sum.wgsl, where the GPU has no atomic addition of floats: with a compare and exchange of the number's bits.
alias Sum = atomic<u32>;

fn add(at: u32, value: f32) {
    var before = atomicLoad(&gradient[at]);
    for (var tried = 0u; tried < MANY; tried++) {
        let swap = atomicCompareExchangeWeak(&gradient[at], before, bitcast<u32>(bitcast<f32>(before) + value));
        if (swap.exchanged) {
            break;
        }
        before = swap.old_value;
    }
}
