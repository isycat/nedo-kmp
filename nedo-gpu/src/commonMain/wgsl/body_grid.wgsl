// The body's triangles sorted into a grid, so that a cloth vertex finds the ones near it in its own cell. As with the
// cloth's grid (cells.wgsl), cell numbers wrap around along each axis, so the body may be anywhere.
//
// A program that starts with this text names BODY_CELLS_LOG, and where the lists of the body's mesh start in `body`.

fn body_cell(p: vec3<f32>, width: f32) -> vec3<i32> {
    return vec3<i32>(floor(p / width));
}

fn body_bucket(c: vec3<i32>) -> u32 {
    let wrapped = vec3<u32>(c & vec3<i32>((1 << BODY_CELLS_LOG) - 1));
    return wrapped.x | (wrapped.y << BODY_CELLS_LOG) | (wrapped.z << (2u * BODY_CELLS_LOG));
}
