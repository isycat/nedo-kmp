// Normalises `kept` for `middle`. See bytes.wgsl for the other way.
fn enter_middle(lane: u32) {
    normalise(lane, NORM2_SCALE, NORM2_SHIFT);
}
