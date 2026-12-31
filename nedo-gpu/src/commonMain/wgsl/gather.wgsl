// What alone.wgsl adds a vertex's own part to where the GPU cannot add floats atomically: the pulls that elastic.wgsl and
// stitch.wgsl wrote down for the vertex's corners before it. See give_later.wgsl.
//
// Behind the pulls lie the mass of every vertex, then where each vertex's corners start in the list that follows, one more
// than there are vertices, then that list. All in one buffer, since WebGPU promises a program no more than eight.
@group(0) @binding(3) var<storage, read> corners: array<f32>;

fn masses() -> u32 {
    return 3u * (3u * scene.faces + 4u * scene.hinges + 3u * scene.stitches);
}

fn mass_of(v: u32) -> f32 {
    return corners[masses() + v];
}

fn pulls_on(v: u32) -> vec3<f32> {
    let rows = masses() + scene.cloth;
    let list = rows + scene.cloth + 1u;
    var g = vec3<f32>();
    let first = bitcast<u32>(corners[rows + v]);
    let end = bitcast<u32>(corners[rows + v + 1u]);
    for (var nth = 0u; nth < MANY; nth++) {
        let n = first + nth;
        if (n >= end) {
            break;
        }
        let c = 3u * bitcast<u32>(corners[list + n]);
        g += vec3<f32>(corners[c], corners[c + 1u], corners[c + 2u]);
    }
    return g;
}
