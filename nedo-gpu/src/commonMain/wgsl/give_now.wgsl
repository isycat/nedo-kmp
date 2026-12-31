// The pull on a corner of the cloth goes straight into the gradient at its vertex. See sum.wgsl.
@group(0) @binding(4) var<storage, read_write> gradient: array<Sum>;

fn give(corner: u32, v: u32, pull: vec3<f32>) {
    add(3u * v, pull.x);
    add(3u * v + 1u, pull.y);
    add(3u * v + 2u, pull.z);
}
