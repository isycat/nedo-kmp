// How far each vertex may go from where contacts were last searched. For most that is the scene's reach. The few that go
// another way than the cloth as a whole, and would leave it within a few steps, get more: twice, or four times as much. What they
// have on top is their extra room, and a search that gives it lists what comes within the search distance and the extra room of
// both sides. So a pair that is not listed stays as far apart as any other however its sides move.
//
// How much each vertex has is its `level`, a number that lies behind the places it was searched at, in the same buffer.
const LEVELS: u32 = 3u;

fn extra_room(level: u32) -> f32 {
    return scene.reach * f32((1u << level) - 1u);
}

// The number of a vertex's level in the buffer of six numbers a vertex that it lies behind.
fn level_at(v: u32) -> u32 {
    return 6u * scene.points + v;
}
