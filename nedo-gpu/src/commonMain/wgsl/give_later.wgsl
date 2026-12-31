// The pull on each corner of the cloth is written down, and alone.wgsl adds up those of each vertex (gather.wgsl): where a GPU cannot
// add floats atomically, that is cheaper than a compare and exchange for each.
@group(0) @binding(4) var<storage, read_write> corners: array<f32>;

fn give(corner: u32, v: u32, pull: vec3<f32>) {
    corners[3u * corner] = pull.x;
    corners[3u * corner + 1u] = pull.y;
    corners[3u * corner + 2u] = pull.z;
}
