// Boxes as a search compares them: along each axis the start and the length in 16 bits each, in the units of cells.wgsl.

// Where a box starts along one axis and how long it is, in one number. A primitive as long as 16 bits reach is near everything there.
fn packed_ends(low: i32, high: i32) -> u32 {
    if (high - low >= 0xffff) {
        return 0xffff0000u;
    }
    return (u32(low) & 0xffffu) | (u32(high - low) << 16u);
}

// How far apart two boxes lie along one axis, in units, but for what lies beyond the reach: that is any number above it. [top]
// says where the seeker's box ends and [around] how long it is, both once it is grown by the reach. [box] is the other's.
fn gap(reach: i32, top: u32, around: u32, box: u32) -> i32 {
    let below = (top - box) & 0xffffu;
    let whole = around + (box >> 16u);
    // Negative when the grown box and the other do not meet. Two so long that they go all the way around always do.
    let within = min(i32(below), i32(whole) - i32(below)) | i32((whole >> 16u) << 15u);
    return max(reach - within, 0);
}
