// Whether the cloth holds the body back. Where the body's triangles are among the possible contacts, the solve carries the body,
// and the body goes no further than the cloth in its way makes room for. Cloth that is hit fast doesn't make it in time. Cloth
// that two parts of the body press between them holds them back too, as far and for many steps, and is not hit: there the body
// falls behind little by little.
@group(0) @binding(1) var<storage, read> candidate: array<i32>;
// Where every vertex was when the step began.
@group(0) @binding(2) var<storage, read> origin: array<i32>;
// Where the body is to be when the step ends.
@group(0) @binding(3) var<storage, read> pose: array<i32>;
// See cells.wgsl. The seventh number counts the steps taken, and CONTROL_HIT is the last one that left the body over HIT behind
// after falling at least FALL of that behind in this step. CONTROL_LET_GO counts the vertices that came to be over LET_GO behind,
// which go through the cloth from then on (commit.wgsl).
@group(0) @binding(4) var<storage, read_write> control: array<atomic<u32>>;
// Where the body was to be when the step began.
@group(0) @binding(5) var<storage, read_write> last_pose: array<i32>;

fn point(cell: vec3<i32>, rest: vec3<i32>) -> Point {
    return Point(cell, bitcast<vec3<f32>>(rest));
}

// The control's second number, read once for the workgroup: see commit.wgsl.
var<workgroup> full: u32;

@compute @workgroup_size(64)
fn held_back(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x % 64u == 0u) {
        full = atomicLoad(&control[1]);
    }
    // A step that met a list with no room is taken again.
    let failed = workgroupUniformLoad(&full) != 0u;
    if (id.x >= scene.points - scene.cloth || failed) {
        return;
    }
    let i = 6u * (scene.cloth + id.x);
    let j = 6u * id.x;
    let to_cell = vec3<i32>(pose[j], pose[j + 1u], pose[j + 2u]);
    let to_rest = vec3<i32>(pose[j + 3u], pose[j + 4u], pose[j + 5u]);
    let at = point(
        vec3<i32>(candidate[i], candidate[i + 1u], candidate[i + 2u]),
        vec3<i32>(candidate[i + 3u], candidate[i + 4u], candidate[i + 5u]),
    );
    let behind = length(way(at, point(to_cell, to_rest)));
    if (behind > HIT * scene.dt) {
        let began = point(
            vec3<i32>(origin[i], origin[i + 1u], origin[i + 2u]),
            vec3<i32>(origin[i + 3u], origin[i + 4u], origin[i + 5u]),
        );
        let due = point(
            vec3<i32>(last_pose[j], last_pose[j + 1u], last_pose[j + 2u]),
            vec3<i32>(last_pose[j + 3u], last_pose[j + 4u], last_pose[j + 5u]),
        );
        let earlier = length(way(began, due));
        if (behind - earlier > FALL * scene.dt) {
            atomicStore(&control[CONTROL_HIT], atomicLoad(&control[6]) + 1u);
        }
        if (behind > LET_GO && earlier <= LET_GO) {
            atomicAdd(&control[CONTROL_LET_GO], 1u);
        }
    }
    last_pose[j] = to_cell.x;
    last_pose[j + 1u] = to_cell.y;
    last_pose[j + 2u] = to_cell.z;
    last_pose[j + 3u] = to_rest.x;
    last_pose[j + 4u] = to_rest.y;
    last_pose[j + 5u] = to_rest.z;
}
