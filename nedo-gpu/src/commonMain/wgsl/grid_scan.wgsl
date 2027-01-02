// What scan.wgsl adds up for the grids of a search, and what goes beside the sum: the largest extents of the triangles and of the
// edges, and whether the search is for only a few. seekers.wgsl reads them there. It could read them from the numbers the GPU keeps, but only atomically, since it adds to
// others of them, and Chrome makes an atomic read into a write on Direct3D 12: there all invocations of the whole search took turns.
@group(0) @binding(4) var<storage, read> control: array<u32>;

fn scan_size() -> u32 {
    return 2u * grid_cells();
}

fn beside() -> vec3<u32> {
    return vec3<u32>(control[CONTROL_FACE_EXTENT], control[CONTROL_EDGE_EXTENT], control[CONTROL_IS_FEW]);
}
