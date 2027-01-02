// A search for only a few vertices. Between two searches for all, most that ask for one are a few that go another way than the rest,
// and nothing is wrong with what is known of the others. So only the few are looked for anew where they are now, and what is listed
// is every pair that a corner of theirs is in. The lists are in bands, which could take these pairs in only by being sorted again, so
// they go behind the bands, and sift.wgsl passes over what the bands have of the same primitives. The next search for only a few is for those of this one
// too, and lists all of their pairs again: there is one such part of a list, and it never holds a pair twice.
//
// No pair is lost by it. A list holds good while every vertex stays within its reach of where it was looked for, whatever
// point that was: a pair of primitives that both stayed out of it is listed by where it was looked for before, and any other now. The NeDO
// reference has no such thing.
//
// It takes the same passes as a search for all. Foresee.wgsl moves only where the few are looked for, and all primitives are sorted into the grids
// again, which costs little. On the way grid.wgsl lists the few, with their triangles and edges, and only those look for others (seekers.wgsl), and
// that is where the time of a search goes. The vertices near a triangle are found by the triangles they are corners of, one of which
// each vertex has to its name.

// Where the vertices, triangles or edges that the search is for are listed, behind the boxes and a triangle of every vertex. See grid.wgsl.
fn few_at(kind: u32) -> u32 {
    return 5u * (scene.all_faces + scene.all_edges) + scene.points
        + select(0u, scene.points, kind > 0u) + select(0u, scene.all_faces, kind > 1u);
}
