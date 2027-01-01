// Carries the whole cloth along by one vector as a step begins, and with it the places its vertices were last searched at.
// That takes nothing through anything: no two vertices come nearer to each other, and every list and every dividing plane
// is as good as before. So none of the room that the last search left is used up by the way all of the cloth goes together,
// and a new search is due only once parts of it have moved apart. The NeDO reference has no such thing.
//
// The body is no part of this: it is met as planes, which hold wherever a vertex is.
@group(0) @binding(1) var<storage, read> wanted: array<i32>;
@group(0) @binding(2) var<storage, read_write> reference: array<i32>;
@group(0) @binding(3) var<storage, read_write> candidate: array<i32>;
// See carried.wgsl. predict.wgsl sets them to zero.
@group(0) @binding(4) var<storage, read_write> carried: array<atomic<i32>>;
// Where the step's own velocity takes each cloth vertex.
@group(0) @binding(5) var<storage, read> inertial: array<i32>;

fn summed(number: u32) -> i32 {
    return atomicLoad(&carried[number]);
}

fn goal(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(wanted[i], wanted[i + 1u], wanted[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(wanted[i + 3u], wanted[i + 4u], wanted[i + 5u])),
    );
}

fn searched(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(reference[i], reference[i + 1u], reference[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(reference[i + 3u], reference[i + 4u], reference[i + 5u])),
    );
}

fn point(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(candidate[i], candidate[i + 1u], candidate[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(candidate[i + 3u], candidate[i + 4u], candidate[i + 5u])),
    );
}

fn thrown(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(inertial[i], inertial[i + 1u], inertial[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(inertial[i + 3u], inertial[i + 4u], inertial[i + 5u])),
    );
}

fn reach(v: u32) -> f32 {
    return scene.reach + extra_room(u32(reference[level_at(v)]));
}

// What a workgroup adds up, which its invocations hand on.
var<workgroup> part: array<atomic<i32>, SUMS>;

fn begin(lane: u32) {
    if (lane < SUMS) {
        atomicStore(&part[lane], 0);
    }
    workgroupBarrier();
}

fn hand_on(lane: u32) {
    workgroupBarrier();
    if (lane < SUMS) {
        let sum = atomicLoad(&part[lane]);
        if (sum != 0) {
            atomicAdd(&carried[lane], sum);
        }
    }
}

// Counts a vertex that goes `far` in a step for every number of steps that it leaves the scene's reach within.
fn count_steps(first: u32, far: f32) {
    for (var next = 0u; next < MOST_STEPS; next++) {
        if (f32(next + 1u) * far > scene.reach) {
            atomicAdd(&part[first + next], 1);
        }
    }
}

@compute @workgroup_size(64)
fn carry_sum(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    begin(lane);
    let v = id.x;
    if (v < scene.cloth) {
        let far = way(searched(v), goal(v));
        let steps = vec3<i32>(clamp(far, vec3<f32>(-LONGEST_WAY), vec3<f32>(LONGEST_WAY)) / step_of_way());
        atomicAdd(&part[0], steps.x);
        atomicAdd(&part[1], steps.y);
        atomicAdd(&part[2], steps.z);
        if (length(far) > reach(v)) {
            atomicAdd(&part[OUT_AS_IS], 1);
        }
        if (v == 0u) {
            atomicAdd(&part[COUNTED], 1);
        }
        count_steps(OUT_WITHIN, length(way(point(v), thrown(v))));
    }
    hand_on(lane);
}

@compute @workgroup_size(64)
fn carry_try(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    begin(lane);
    let v = id.x;
    if (v < scene.cloth) {
        if (length(way(searched(v), goal(v)) - together()) > reach(v)) {
            atomicAdd(&part[OUT_CARRIED], 1);
        }
        count_steps(OUT_WITHIN + MOST_STEPS, length(way(point(v), thrown(v)) - together()));
    }
    hand_on(lane);
}

@compute @workgroup_size(64)
fn carry(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= scene.cloth || !is_carried()) {
        return;
    }
    let ahead = together();
    let from_there = searched(v);
    let from_here = point(v);
    let there = settled(Point(from_there.cell, from_there.rest + ahead));
    let here = settled(Point(from_here.cell, from_here.rest + ahead));
    let there_bits = bitcast<vec3<i32>>(there.rest);
    let here_bits = bitcast<vec3<i32>>(here.rest);
    let i = 6u * v;
    for (var axis = 0u; axis < 3u; axis++) {
        reference[i + axis] = there.cell[axis];
        reference[i + 3u + axis] = there_bits[axis];
        candidate[i + axis] = here.cell[axis];
        candidate[i + 3u + axis] = here_bits[axis];
    }
}
