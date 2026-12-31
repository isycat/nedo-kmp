// Pairs are listed in the order of how far apart they were when they were found, in BANDS bands of distance. As
// `BUCKET_FRACS` of the NeDO reference's `CountingEngine` (Apache 2.0, see third-party/README.md): a pass that knows how
// far things have moved since, and how near a pair must be to matter to it, stops at the end of the last band that can
// hold such a pair.
const BANDS: u32 = 16u;
// Where a pair's second number holds its band between being found and being sorted.
const BAND_SHIFT: u32 = 27u;

// The band that starts last at or below this share of the search distance. The bands start at
// 0, .10, .15, .20, .25, .30, .36, .42, .48, .54, .60, .66, .72, .78, .85 and .92 of it, as in the reference. Those numbers
// lie on three straight lines, so the band is worked out: a table that is looked through would lie in main memory on CUDA.
fn band_at(share: f32) -> u32 {
    return u32(clamp(min(share * 20.0 - 1.0, min(share * (1.0 / 0.06), (share + 0.13) * (1.0 / 0.07))), 0.0, f32(BANDS - 1u)));
}

// Never too far a band: a distance counts as a little less than it was measured.
fn band_of(distance: f32) -> u32 {
    return band_at((distance - 0.00002) / (scene.query * 1.002));
}

// The last band that can hold a pair no further apart than this. Never too near a band: rounding errs outward.
fn last_band(distance: f32) -> u32 {
    return band_at(distance / scene.query + 0.00001);
}
