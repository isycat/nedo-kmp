// Positions as the programs that work on pairs read them. Along each axis a whole number of `1 / scene.spots` metres that
// wraps around, and in the fourth number what rounding to that left over, in thousandths of a step. Each is one load
// where the six numbers of a `Point` are six, as the NeDO reference packs its positions in fours for the same passes.
//
// The way between two spots is as exact as that between two points as long as it is shorter than half the range, which
// the scene is made for: no triangle or edge is that long.
const LEFT: f32 = 1023.0;

fn spot_of(p: Point) -> vec4<i32> {
    let rest = p.rest * scene.spots;
    let whole = round(rest);
    let left = vec3<u32>(round((rest - whole + 0.5) * LEFT));
    return vec4<i32>(p.cell * i32(scene.spots * GRID) + vec3<i32>(whole), i32(left.x | (left.y << 10u) | (left.z << 20u)));
}

// With a vertex's level (room.wgsl) in the two bits that are free: only a search reads it there.
fn levelled(spot: vec4<i32>, level: u32) -> vec4<i32> {
    return vec4<i32>(spot.xyz, spot.w | i32(level << 30u));
}

fn level_of(spot: vec4<i32>) -> u32 {
    return u32(spot.w) >> 30u;
}

// With a mark in the last of these bits, for the passes that compare boxes: see wrap.wgsl.
fn marked(spot: vec4<i32>, is_marked: bool) -> vec4<i32> {
    return vec4<i32>(spot.xyz, spot.w | select(0, i32(0x80000000u), is_marked));
}

fn has_mark(spot: vec4<i32>) -> bool {
    return spot.w < 0;
}

fn left_over(spot: vec4<i32>) -> vec3<i32> {
    return (vec3<i32>(spot.w) >> vec3<u32>(0u, 10u, 20u)) & vec3<i32>(1023);
}

// The way from a to b.
fn between(a: vec4<i32>, b: vec4<i32>) -> vec3<f32> {
    return (vec3<f32>(b.xyz - a.xyz) + vec3<f32>(left_over(b) - left_over(a)) * (1.0 / LEFT)) * scene.spot;
}

// Boxes of spots count in whole steps of this many of them, so that both ends of one along an axis fit into one number
// and wrap around as spots do.
const COARSE_LOG: u32 = 16u;
const COARSE: f32 = 65536.0;

// How many coarse steps a box is grown by to grow by `pad` metres. More than all there are is as good as all.
fn coarsely(pad: f32) -> i32 {
    return i32(ceil(min(pad * (scene.spots / COARSE), COARSE)));
}

// Both ends of a box along one axis: it starts at `base` plus `low` and ends at `base` plus `high`, in spots, and is
// grown by `pad` coarse steps.
fn bound(base: i32, low: i32, high: i32, pad: i32) -> u32 {
    let first = ((base + low) >> COARSE_LOG) - pad;
    let last = ((base + high) >> COARSE_LOG) + 1 + pad;
    // One as long as there are steps is near everything.
    if (((high - low) >> COARSE_LOG) + 2 * pad + 2 >= 0xffff) {
        return 0xffff0000u;
    }
    return (u32(first) & 0xffffu) | (u32(last) << 16u);
}
