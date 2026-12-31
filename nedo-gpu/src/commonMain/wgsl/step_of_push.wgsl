// How many contacts can push and grip a vertex the same way as hard as any can before their sum has no room in 32 bits.
// The load grows with the square of the depth, so it takes four times as many that are half as deep.
const HARDEST: f32 = 16.0;

// What one stands for, N, where forces between pairs are added up in whole numbers. No contact pushes harder than one as
// deep as its radius, and friction holds with no more than its share of that.
fn step_of_push() -> f32 {
    let cloth = scene.cloth_stiffness * scene.cloth_radius * (1.0 + scene.cloth_friction);
    let body = scene.pair_stiffness * scene.body_radius * (1.0 + scene.body_friction);
    return max(max(cloth, body), 1e-9) * HARDEST / 2147483648.0;
}
