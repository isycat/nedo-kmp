// Stays: each group of stayed vertices is pulled back along its vertices' axes, by how far forward along them the
// group has gone on the whole. A group that has gone backward is not pulled. One workgroup works out one group's pull:
// each of its invocations adds up every 64th of the group's vertices, one of them adds those sums, and writes the pull
// after the groups' own numbers, where alone.wgsl finds it. One invocation going through all the cloth for its group
// took 9 ms of 32 at 20,000 vertices on an L4, measured.
@group(0) @binding(1) var<storage, read> positions: array<i32>;
// Six numbers per vertex: the axis it is stayed along, its height along that axis, its share of its group and the
// group's number. Then two per group: the hardest it is pulled, N, and how far it has gone by then, m. Then one per
// group, which this program writes: how hard it is pulled now, N.
@group(0) @binding(2) var<storage, read_write> stays: array<f32>;
// Where each group's vertices start in the list that follows, one more than there are groups, then that list.
@group(0) @binding(3) var<storage, read> members: array<u32>;

// Invocations in a workgroup, as `@workgroup_size` has it, and what each has added up.
const LANES: u32 = 64u;
var<workgroup> parts: array<f32, LANES>;

fn point(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(positions[i], positions[i + 1u], positions[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(positions[i + 3u], positions[i + 4u], positions[i + 5u])),
    );
}

@compute @workgroup_size(64)
fn stay(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let group = id.x;
    if (group >= scene.stay_groups) {
        return;
    }
    let list = scene.stay_groups + 1u;
    var part = 0.0;
    for (var n = members[group] + lane; n < members[group + 1u]; n += LANES) {
        let v = members[list + n];
        let s = 6u * v;
        let axis = vec3<f32>(stays[s], stays[s + 1u], stays[s + 2u]);
        part += stays[s + 4u] * (dot(axis, coordinates(point(v))) - stays[s + 3u]);
    }
    parts[lane] = part;
    workgroupBarrier();
    if (lane == 0u) {
        var gone = 0.0;
        for (var i = 0u; i < LANES; i++) {
            gone += parts[i];
        }
        let own = 6u * scene.cloth + 2u * group;
        stays[6u * scene.cloth + 2u * scene.stay_groups + group] = stays[own] * clamp(gone / stays[own + 1u], 0.0, 1.0);
    }
}
