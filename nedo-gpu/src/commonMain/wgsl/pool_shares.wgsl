// Adds up what each tile of vertices came to, where pool_later.wgsl has kept them apart.
@group(0) @binding(1) var<storage, read_write> pooled: array<vec4<f32>>;

// Each quarter of WIDTH has SHARES lanes, which add up a share of the tiles each.
const QUARTERS: u32 = WIDTH / 4u;
const SHARES: u32 = 192u / QUARTERS;
var<workgroup> shares: array<vec4<f32>, 192>;

// What the tile `ahead` turns after the one at `at` came to, or nothing past the last.
fn pool(at: u32, ahead: u32) -> vec4<f32> {
    let there = at + ahead * SHARES * QUARTERS;
    let count = arrayLength(&pooled);
    return select(vec4<f32>(), pooled[min(there, count - 1u)], there < count);
}

// Leaves the sum of all states in `held`.
fn sum_up(lane: u32) {
    let tiles = (scene.cloth + TILE - 1u) / TILE;
    let quarter = lane % QUARTERS;
    var share = vec4<f32>();
    // Many reads on their way at once: one after the other, the lanes would mostly wait for memory.
    let own = lane / QUARTERS;
    if (own < SHARES) {
        for (var tile = own; tile < tiles; tile += 8u * SHARES) {
            let at = tile * QUARTERS + quarter;
            share += pool(at, 0u) + pool(at, 1u) + pool(at, 2u) + pool(at, 3u)
                + pool(at, 4u) + pool(at, 5u) + pool(at, 6u) + pool(at, 7u);
        }
    }
    shares[lane] = share;
    workgroupBarrier();
    if (lane < QUARTERS) {
        for (var other = lane + QUARTERS; other < SHARES * QUARTERS; other += QUARTERS) {
            share += shares[other];
        }
        for (var i = 0u; i < 4u; i++) {
            held[4u * lane + i] = share[i];
        }
    }
}
