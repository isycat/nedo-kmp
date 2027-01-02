// Whether cloth was hit by flying into something: whether this step took more speed than HIT from any of it. held_back.wgsl sees a hit by what the cloth does to a body, and a body that stands still is never behind.
// Here it is the cloth that did not get where its velocity took it.
@group(0) @binding(1) var<storage, read> candidate: array<i32>;
// Where the step's own velocity takes each cloth vertex.
@group(0) @binding(2) var<storage, read> inertial: array<i32>;
// See held_back.wgsl.
@group(0) @binding(3) var<storage, read_write> control: array<atomic<u32>>;

fn point(cell: vec3<i32>, rest: vec3<i32>) -> Point {
    return Point(cell, bitcast<vec3<f32>>(rest));
}

// The control's second number, read once for the workgroup: see commit.wgsl.
var<workgroup> full: u32;

@compute @workgroup_size(64)
fn slowed(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x % 64u == 0u) {
        full = atomicLoad(&control[1]);
    }
    let failed = workgroupUniformLoad(&full) != 0u;
    if (id.x >= scene.cloth || failed) {
        return;
    }
    let i = 6u * id.x;
    let at = point(
        vec3<i32>(candidate[i], candidate[i + 1u], candidate[i + 2u]),
        vec3<i32>(candidate[i + 3u], candidate[i + 4u], candidate[i + 5u]),
    );
    let led = point(
        vec3<i32>(inertial[i], inertial[i + 1u], inertial[i + 2u]),
        vec3<i32>(inertial[i + 3u], inertial[i + 4u], inertial[i + 5u]),
    );
    if (length(way(at, led)) > HIT * scene.dt) {
        atomicStore(&control[CONTROL_HIT], atomicLoad(&control[6]) + 1u);
    }
}
