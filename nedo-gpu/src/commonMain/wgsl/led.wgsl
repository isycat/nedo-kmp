// Which vertices of the cloth are held where they are told to go, a bit each: see GpuSolver.solveOnly. What pulls only on those is left out.
@group(0) @binding(5) var<storage, read> led: array<u32>;

fn are_led(ids: vec4<u32>) -> bool {
    let bits = vec4<u32>(led[ids.x / 32u], led[ids.y / 32u], led[ids.z / 32u], led[ids.w / 32u]) >> (ids % vec4<u32>(32u));
    return (bits.x & bits.y & bits.z & bits.w & 1u) != 0u;
}
