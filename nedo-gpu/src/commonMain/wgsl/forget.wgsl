// Empties a table of what pairs have given. See holds.wgsl.
@group(0) @binding(1) var<storage, read_write> keeping: array<u32>;
@group(0) @binding(2) var<storage, read> control: array<u32>;
// The table that the step read.
@group(0) @binding(3) var<storage, read> kept: array<u32>;

fn empty(place: u32, lost: u32) {
    if (place == 0u) {
        keeping[0] = lost;
        keeping[1] = 0u;
    }
    if (place < (arrayLength(&keeping) - HOLD_HEAD) / HOLD) {
        keeping[HOLD_HEAD + HOLD * place] = NO_HOLD;
    }
}

@compute @workgroup_size(64)
fn forget(@builtin(global_invocation_id) id: vec3<u32>) {
    empty(id.x, 0u);
}

// Before the end of a time step fills the table. The pairs that found no room in earlier steps stay counted, so
// that a look at the count after many steps misses none. A step that met a list with no room (the control's second
// number) keeps nothing, and leaves the table as it is.
@compute @workgroup_size(64)
fn forget_for_step(@builtin(global_invocation_id) id: vec3<u32>) {
    if (control[1] == 0u) {
        empty(id.x, kept[0]);
    }
}
