// Turns counts into where each one's list starts: a start becomes the sum of the counts before it, and one more beyond the
// last holds the sum of them all. Two passes: each workgroup adds up a block of BLOCK counts, and then goes through its
// block again and writes the starts, with what all blocks before it came to.
//
// A program that starts with this text says how many counts there are, a multiple of four, as `fn scan_size() -> u32`, and as
// `fn beside() -> vec3<u32>` what else to write after the sum of them all.
@group(0) @binding(1) var<storage, read> tally: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> starts: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> sums: array<u32>;

const LANES: u32 = 256u;
const LANES_A_ROW: u32 = 16u;
// Each invocation takes FOURS times four counts next to each other.
const FOURS: u32 = 4u;
const BLOCK: u32 = 4u * FOURS * LANES;
var<workgroup> shares: array<u32, LANES>;
var<workgroup> rows: array<u32, LANES / LANES_A_ROW>;
var<workgroup> blocks_before: atomic<u32>;

// The sum of what the invocations before this one have, given what it has itself. They come here together.
fn before(lane: u32, mine: u32) -> u32 {
    shares[lane] = mine;
    workgroupBarrier();
    let row = lane / LANES_A_ROW;
    var sum = 0u;
    for (var i = row * LANES_A_ROW; i < lane; i++) {
        sum += shares[i];
    }
    if (lane % LANES_A_ROW == LANES_A_ROW - 1u) {
        rows[row] = sum + mine;
    }
    workgroupBarrier();
    for (var i = 0u; i < row; i++) {
        sum += rows[i];
    }
    return sum;
}

fn counts(at: u32) -> vec4<u32> {
    if (4u * at >= scan_size()) {
        return vec4<u32>();
    }
    return tally[at];
}

// The sum of an invocation's counts of a block.
fn share_of(first: u32) -> u32 {
    var all = vec4<u32>();
    for (var i = 0u; i < FOURS; i++) {
        all += counts(first + i);
    }
    return all.x + all.y + all.z + all.w;
}

@compute @workgroup_size(LANES)
fn scan_blocks(@builtin(workgroup_id) block: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let mine = share_of((block.x * LANES + lane) * FOURS);
    let sum = before(lane, mine);
    if (lane == LANES - 1u && block.x * BLOCK < scan_size()) {
        sums[block.x] = sum + mine;
    }
}

@compute @workgroup_size(LANES)
fn scan_starts(@builtin(workgroup_id) block: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let first = (block.x * LANES + lane) * FOURS;
    let mine = share_of(first);
    if (lane == 0u) {
        atomicStore(&blocks_before, 0u);
    }
    // That waits for all of them.
    var running = before(lane, mine);
    var blocks = 0u;
    for (var i = lane; i < block.x; i += LANES) {
        blocks += sums[i];
    }
    atomicAdd(&blocks_before, blocks);
    workgroupBarrier();
    running += atomicLoad(&blocks_before);
    if (lane == LANES - 1u && block.x == (scan_size() - 1u) / BLOCK) {
        starts[scan_size() / 4u] = vec4<u32>(running + mine, beside());
    }
    if (4u * first >= scan_size()) {
        return;
    }
    for (var i = first; i < min(first + FOURS, scan_size() / 4u); i++) {
        let four = tally[i];
        let y = running + four.x;
        let z = y + four.y;
        let w = z + four.z;
        starts[i] = vec4<u32>(running, y, z, w);
        running = w + four.w;
    }
}
