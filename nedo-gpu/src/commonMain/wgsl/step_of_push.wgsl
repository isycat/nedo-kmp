// How many steps the hardest push of a contact makes: 2^27. A sum of its own for whole lots of them keeps the sum of what is
// left over small: that is half a lot at most, so it takes over a thousand contacts of one vertex that all push the same way,
// each with the most that can be left over, to run past 32 bits.
const HARDEST: f32 = 134217728.0;
const LOT: f32 = 4194304.0;

// What one step stands for, N, where forces between pairs are added up in whole numbers. No contact pushes harder than one as
// deep as its radius, and friction holds with no more than its share of that.
fn step_of_push() -> f32 {
    let cloth = scene.cloth_stiffness * scene.cloth_radius * (1.0 + scene.cloth_friction);
    let body = scene.pair_stiffness * scene.body_radius * (1.0 + scene.body_friction);
    return max(max(cloth, body), 1e-9) / HARDEST;
}

// The force along x, y and z that three sums stand for.
fn force_of(left: vec3<i32>, lots: vec3<i32>) -> vec3<f32> {
    return (vec3<f32>(lots) * LOT + vec3<f32>(left)) * step_of_push();
}
