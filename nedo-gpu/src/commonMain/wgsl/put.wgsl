// Puts what a pair has given into the table `keeping` of the program this text is part of. See holds.wgsl. Pairs
// get to the table in any order, so a place is taken with a compare and exchange of its first number.
fn hold_put(key: vec2<u32>, given: vec3<u32>) {
    let places = (arrayLength(&keeping) - HOLD_HEAD) / HOLD;
    var place = hold_place(key, places);
    var passed = 0u;
    for (var turn = 0u; turn < MANY; turn++) {
        if (passed >= places) {
            break;
        }
        let at = HOLD_HEAD + HOLD * place;
        let swap = atomicCompareExchangeWeak(&keeping[at], NO_HOLD, key.x);
        if (swap.exchanged) {
            atomicStore(&keeping[at + 1u], key.y);
            atomicStore(&keeping[at + 2u], given.x);
            atomicStore(&keeping[at + 3u], given.y);
            atomicStore(&keeping[at + 4u], given.z);
            atomicAdd(&keeping[1], 1u);
            return;
        }
        // An exchange may fail though the place is free, and is then tried again.
        if (swap.old_value != NO_HOLD) {
            place = (place + 1u) & (places - 1u);
            passed++;
        }
    }
    atomicAdd(&keeping[0], 1u);
}
