// What is added up over all of the cloth as a step begins (carry.wgsl), for a program that names `summed`. First the sum of the
// ways from where each vertex was searched to where it is wanted, in whole steps of `step_of_way`. Then how many vertices are
// wanted out of reach as things are, and how many once all are carried. Then how many would go out of the scene's reach at
// their velocity within 1, 2, 3 and so on steps, as things are, and again once all are carried.
const OUT_AS_IS: u32 = 3u;
const OUT_CARRIED: u32 = 4u;
const OUT_WITHIN: u32 = 5u;
const MOST_STEPS: u32 = 4u;
// One if all that was added up, and zero in a step that begins with a search anyway.
const COUNTED: u32 = 13u;
const SUMS: u32 = 14u;

// A search gives vertices extra room (room.wgsl) while no more than one in this many needs it.
const FEW_FAR: i32 = 50;

// The longest way along an axis that counts in full, m: 37 m/s in a step of a 300th of a second.
const LONGEST_WAY: f32 = 0.125;

// Fine enough to say it to far less than matters, and coarse enough that no sum runs over 31 bits.
fn step_of_way() -> f32 {
    return LONGEST_WAY * f32(scene.cloth) / 2147000000.0;
}

// The mean way of all.
fn together() -> vec3<f32> {
    return vec3<f32>(vec3<i32>(summed(0u), summed(1u), summed(2u))) * (step_of_way() / f32(scene.cloth));
}

// Cloth that is held, or lies still while the rest goes on, is better off not carried: then all stay where they are.
fn is_carried() -> bool {
    return summed(OUT_CARRIED) <= summed(OUT_AS_IS);
}

// How far all of the cloth is carried in this step.
fn along() -> vec3<f32> {
    return select(vec3<f32>(), together(), is_carried());
}

// How many steps a search is to last: the most that few vertices need extra room for.
fn steps_to_last() -> u32 {
    let first = OUT_WITHIN + select(0u, MOST_STEPS, is_carried());
    var steps = 0u;
    for (var next = 0u; next < MOST_STEPS; next++) {
        if (summed(COUNTED) == 0 || summed(first + next) * FEW_FAR > i32(scene.cloth)) {
            break;
        }
        steps = next + 1u;
    }
    return steps;
}
