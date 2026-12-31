// Moves what pairs have given from a table into a larger one, which was emptied for it. See holds.wgsl.
@group(0) @binding(1) var<storage, read> kept: array<u32>;
@group(0) @binding(2) var<storage, read_write> keeping: array<atomic<u32>>;

@compute @workgroup_size(64)
fn rehash(@builtin(global_invocation_id) id: vec3<u32>) {
    let place = id.x;
    if (place >= (arrayLength(&kept) - HOLD_HEAD) / HOLD) {
        return;
    }
    let at = HOLD_HEAD + HOLD * place;
    if (kept[at] != NO_HOLD) {
        hold_put(vec2<u32>(kept[at], kept[at + 1u]), vec3<u32>(kept[at + 2u], kept[at + 3u], kept[at + 4u]));
    }
}
