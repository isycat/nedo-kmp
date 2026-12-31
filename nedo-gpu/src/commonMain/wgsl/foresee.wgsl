// The start of a search: picks where every vertex is looked for. That is not where it is but ahead of it, on the way its
// velocity takes it this step. A list holds good while every vertex stays within the scene's reach of where it was looked
// for, whatever that point was, so here a vertex has all of that reach left around where it is expected to end up. The
// NeDO reference searches where the cloth is, and searches again on the way.
@group(0) @binding(1) var<storage, read> candidate: array<i32>;
// The first guess of where the step takes each cloth vertex, which is about where its own velocity does.
@group(0) @binding(2) var<storage, read> wanted: array<i32>;
@group(0) @binding(3) var<storage, read_write> reference: array<i32>;

// The share of the reach that a vertex may be behind the point it is looked for at.
const LEAD: f32 = 0.95;

fn point(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(candidate[i], candidate[i + 1u], candidate[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(candidate[i + 3u], candidate[i + 4u], candidate[i + 5u])),
    );
}

fn guessed(v: u32) -> Point {
    let i = 6u * v;
    return Point(
        vec3<i32>(wanted[i], wanted[i + 1u], wanted[i + 2u]),
        bitcast<vec3<f32>>(vec3<i32>(wanted[i + 3u], wanted[i + 4u], wanted[i + 5u])),
    );
}

fn put_reference(v: u32, p: Point) {
    let i = 6u * v;
    let bits = bitcast<vec3<i32>>(p.rest);
    reference[i] = p.cell.x;
    reference[i + 1u] = p.cell.y;
    reference[i + 2u] = p.cell.z;
    reference[i + 3u] = bits.x;
    reference[i + 4u] = bits.y;
    reference[i + 5u] = bits.z;
}

@compute @workgroup_size(64)
fn foresee(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v >= scene.points) {
        return;
    }
    var at = point(v);
    if (v < scene.cloth) {
        let ahead = way(at, guessed(v));
        at.rest += ahead * min(1.0, LEAD * scene.reach / max(length(ahead), TINY));
    }
    put_reference(v, at);
}

// The start of a search between proposals: every vertex is looked for where it is. What stopped it there may be the body, and
// it must be free to go back as far as on.
@compute @workgroup_size(64)
fn stand(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = id.x;
    if (v < scene.points) {
        put_reference(v, point(v));
    }
}
