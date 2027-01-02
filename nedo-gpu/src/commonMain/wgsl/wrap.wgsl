// Makes the box of every triangle and edge once, so that the many pairs each is in need only compare boxes. The second of
// the passes that sift the pairs (sift.wgsl). As `_build_prim_bounds` and `build_primitive_boxes` of the NeDO reference.
@group(0) @binding(1) var<storage, read> net: array<u32>;
@group(0) @binding(2) var<storage, read> spots: array<vec4<i32>>;
@group(0) @binding(3) var<storage, read_write> bounds: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> control: array<u32>;
// The way each vertex moves.
@group(0) @binding(5) var<storage, read> moves: array<vec4<f32>>;

// The least and the most of a primitive's coordinates from its first corner on, in spots, and its longest move, and whether
// any corner was searched for again. See few.wgsl.
struct Extent {
    base: vec3<i32>,
    low: vec3<i32>,
    high: vec3<i32>,
    far: f32,
    again: bool,
}

fn with_corner(extent: Extent, corner: u32) -> Extent {
    let spot = spots[corner];
    let away = spot.xyz - extent.base;
    return Extent(
        extent.base, min(extent.low, away), max(extent.high, away), max(extent.far, length(moves[corner].xyz)),
        extent.again || has_mark(spot),
    );
}

fn extent_of(p: u32) -> Extent {
    let is_edge = p >= scene.all_faces;
    let at = select(net[NET_FACES] + 3u * p, net[NET_EDGES] + 2u * (p - scene.all_faces), is_edge);
    let first = net[at];
    let spot = spots[first];
    var extent = Extent(spot.xyz, vec3<i32>(), vec3<i32>(), length(moves[first].xyz), has_mark(spot));
    extent = with_corner(extent, net[at + 1u]);
    if (!is_edge) {
        extent = with_corner(extent, net[at + 2u]);
    }
    return extent;
}

fn put_bounds(p: u32, extent: Extent, pad: f32, does_move: bool) {
    let grown = coarsely(pad);
    bounds[scene.points + p] = vec4<u32>(
        bound(extent.base.x, extent.low.x, extent.high.x, grown),
        bound(extent.base.y, extent.low.y, extent.high.y, grown),
        bound(extent.base.z, extent.low.z, extent.high.z, grown),
        told_of(does_move, extent.again),
    );
}

// Boxes that meet when a pair may touch: a triangle's has all of the distance, and of two edges' each has half.
@compute @workgroup_size(64)
fn wrap_touch(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = numbered(id);
    if (p >= scene.all_faces + scene.all_edges) {
        return;
    }
    let extent = extent_of(p);
    let share = select(1.0, 0.5, p >= scene.all_faces);
    // Spots are rounded, to far less than this.
    put_bounds(p, extent, share * touch_radius() + 1e-6, true);
}

// Boxes that meet when a pair may meet during the move.
@compute @workgroup_size(64)
fn wrap_move(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = numbered(id);
    if (p >= scene.all_faces + scene.all_edges) {
        return;
    }
    let extent = extent_of(p);
    let high = extent.high;
    let low = extent.low;
    // Named first: naga writes a difference of two members of a struct as Metal code that does not compile.
    let across = vec3<f32>(high - low) / scene.spots;
    let size = max(across.x, max(across.y, across.z));
    let reach = f32(control[CONTROL_MOVE + FURTHEST]);
    let pad = (extent.far + BOX_MARGINS * margin_at(reach) + BOX_EXTENT * size) * SLACK + BOX_REACH * reach;
    put_bounds(p, extent, pad, extent.far > 0.0);
}
