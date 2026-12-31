// How a single invocation sets the number of workgroups of the passes of one kind, in the buffer `counts` of the
// program this text is part of.
fn groups_of(size: u32, items: u32) -> u32 {
    return (items + size - 1u) / size;
}

fn groups(items: u32) -> u32 {
    return groups_of(64u, items);
}

// Past ROW workgroups along x they go on along y, and the last row may then have more than there is work for.
fn allow(kind: u32, workgroups: u32) {
    counts[3u * kind] = min(workgroups, ROW);
    counts[3u * kind + 1u] = (workgroups + ROW - 1u) / ROW;
    counts[3u * kind + 2u] = 1u;
}
