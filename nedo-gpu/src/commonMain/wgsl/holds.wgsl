// What the pairs in contact have given, kept from one time step to the next: a table that each pair finds its place
// in by its own two numbers, whatever place it has in the list of the search that found it. As `PairHolds` on the
// processor.
//
// The table's first number counts the pairs that found no room, and its second the pairs that have a place. Places
// follow, a power of two of them, HOLD numbers each: the pair's two numbers, then the bits of the three numbers it
// has given. A pair looks for its place from
// where `hold_place` sends it and on through the places after that, round the table. The table is made twice as
// large as the pairs expected in it, so that the search is two or three places long.

// Numbers per place, and in front of the places.
const HOLD: u32 = 5u;
const HOLD_HEAD: u32 = 2u;
// The first number of a place nobody has taken.
const NO_HOLD: u32 = 0xffffffffu;
// The bit of a pair's first number that says it is a pair of edges, not of a vertex and a triangle.
const EDGE_PAIR: u32 = 0x80000000u;

// Where in a table of `places` places, a power of two, the pair `key` starts looking for its place. The mixing is
// lowbias32 of Chris Wellons' hash-prospector, which is in the public domain.
fn hold_place(key: vec2<u32>, places: u32) -> u32 {
    var mixed = key.x ^ (key.y * 0x9e3779b1u);
    mixed ^= mixed >> 16u;
    mixed *= 0x7feb352du;
    mixed ^= mixed >> 15u;
    mixed *= 0x846ca68bu;
    mixed ^= mixed >> 16u;
    return mixed & (places - 1u);
}
