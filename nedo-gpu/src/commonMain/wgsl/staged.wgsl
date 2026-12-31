// The weights a workgroup has at hand: those of the step it works, and of the next one, which are on their way
// meanwhile. As the fused kernels of the NeDO reference (`nedo/nn/fused.py`), a workgroup fetches every weight once, and all
// its vertices use it from there. A program says where its weights start, as FIRST_WEIGHT, and how many STEPS it takes: see
// `Staging`.
const STAGE: u32 = 4u * WIDTH;
// From one input's weights in there to the next one's. See `Tiling.stageGap`.
const STAGE_ROW: u32 = QUARTER + STAGE_GAP;
const HELD: u32 = 16u * STAGE_ROW;
var<workgroup> staged: array<vec4<real>, 2u * HELD>;
var<private> steps_taken: u32;

// Where the i-th vector of a step lies in there.
fn stage_place(i: u32) -> u32 {
    return i + i / QUARTER * STAGE_GAP;
}

// Fetches what the first step needs. A barrier must follow.
fn stage_first(lane: u32) {
    for (var row = 0u; row < STAGE / LANES; row++) {
        let i = lane + row * LANES;
        staged[stage_place(i)] = weights[FIRST_WEIGHT + i];
    }
}
