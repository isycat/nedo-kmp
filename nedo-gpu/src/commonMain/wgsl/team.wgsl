// What the TEAM invocations of a subgroup, which a GPU runs in step, can do together at once: here take places in a list.
// Where a GPU has no such teams, or does not say beforehand how large they are, no_team.wgsl stands in for this. As the
// warps of the NeDO reference's `CountingEngine` (`nedo/collision/counting.py`, Apache 2.0, see third-party/README.md).
//
// All of a team have to come here together. A program that has this text says how large a team is, as
// `const TEAM: u32`, and has numbers to count by in `control`.
// How many of those with a bit in [mask] come before this invocation.
fn turn_among(mask: u32, me: Lane) -> u32 {
    return countOneBits(mask & ((1u << me.number) - 1u));
}

// Takes [count] places from the number `control[counted]`, once for the whole team, and gives the first.
fn take_places(count: u32, counted: u32, me: Lane) -> u32 {
    var first = 0u;
    if (me.number == 0u) {
        first = atomicAdd(&control[counted], count);
    }
    return subgroupBroadcast(first, 0u);
}

// A place in the list that `control[counted]` counts, for each invocation that wants one.
fn take_place(wants: bool, counted: u32, me: Lane) -> u32 {
    let all = subgroupBallot(wants).x;
    if (all == 0u) {
        return 0u;
    }
    return take_places(countOneBits(all), counted, me) + turn_among(all, me);
}
