// What is added up over all vertices as a step begins (carry.wgsl), for a program that names `summed`. First the sum of the
// ways from where each vertex was searched to where it is wanted, in whole steps of `step_of_way`, or where the lists hold a
// body too, of the ways that its vertices are to go in the step. Then two numbers that say whether to carry them: how many
// vertices are wanted out of reach as things are, and how many once all are carried. Where the lists hold a body, how many of
// the cloth's have a shorter way to go once all are carried, and how many have not. Then how many would go out of the scene's
// reach at their velocity within 1, 2, 3 and so on steps, as things are, and again once all are carried.
const WORSE_AS_IS: u32 = 3u;
const WORSE_CARRIED: u32 = 4u;
const OUT_WITHIN: u32 = 5u;
const MOST_STEPS: u32 = 4u;
// Zero if none of that was added up, one if it was in a step that begins with a search whatever it says, and two in others.
const COUNTED: u32 = 13u;
const SUMS: u32 = 14u;

// A search gives vertices extra room (room.wgsl) while no more than one in this many needs it.
const FEW_FAR: i32 = 50;

// It gives them the room that this one step takes while no more than one in this many goes out of the scene's reach.
const FEW_FAST: i32 = 3;

// The longest way along an axis that counts in full, m: 37 m/s in a step of a 300th of a second.
const LONGEST_WAY: f32 = 0.125;

// Whether the lists hold a body, which then leads the way.
fn with_body() -> bool {
    return scene.points > scene.cloth;
}

// How many vertices the mean way is that of.
fn leading() -> f32 {
    return f32(select(scene.cloth, scene.points - scene.cloth, with_body()));
}

// Fine enough to say it to far less than matters, and coarse enough that no sum runs over 31 bits.
fn step_of_way() -> f32 {
    return LONGEST_WAY * leading() / 2147000000.0;
}

// The mean way of the cloth, or of the body where the lists hold one.
fn together() -> vec3<f32> {
    return vec3<f32>(vec3<i32>(summed(0u), summed(1u), summed(2u))) * (step_of_way() / leading());
}

// Cloth that is held, or lies still while the rest goes on, is better off not carried: then all stay where they are.
fn is_carried() -> bool {
    return summed(WORSE_CARRIED) <= summed(WORSE_AS_IS);
}

// How far all is carried in this step.
fn along() -> vec3<f32> {
    return select(vec3<f32>(), together(), is_carried());
}

// How many steps a search is to last: the most that few vertices need extra room for.
fn steps_to_last() -> u32 {
    let first = OUT_WITHIN + select(0u, MOST_STEPS, is_carried());
    var steps = 0u;
    for (var next = 0u; next < MOST_STEPS; next++) {
        if (summed(COUNTED) < 2 || summed(first + next) * FEW_FAR > i32(scene.points)) {
            break;
        }
        steps = next + 1u;
    }
    return steps;
}

// Whether few vertices are so fast that the search as the step begins had better give them the room to end it.
fn few_are_fast() -> bool {
    return summed(COUNTED) > 0 && summed(OUT_WITHIN + select(0u, MOST_STEPS, is_carried())) * FEW_FAST <= i32(scene.points);
}
