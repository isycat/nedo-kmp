// The learned optimizer's network as the NeDO reference's fused kernels work it (`nedo/nn/fused.py`, Apache 2.0, see
// third-party/nedo): the same four programs, the same tiles of weights, the same numbers in each lane's registers. Triton
// writes those kernels out for NeDO; here it is done by hand, after what Triton makes of them for a card like the L4.
//
// A workgroup has WARPS warps of 32 lanes, and each warp works on 16 vertices, a row of its matrices each. A lane of a
// warp is its row group g and its column pair j, and it holds of every 16 by 16 block of states rows g and g + 8, columns
// 2j, 2j + 1, 2j + 8 and 2j + 9, as the card's matrix cores take and give them. What one layer makes is thus where the next needs it.
//
// Fused.kt writes what comes before this: WARPS, MIN_LOG_SCALE and where each tensor starts. What goes with the size
// of the cloth is read from the lengths of buffers, so that the programs made ahead of time serve every cloth.
#define LANES (32 * WARPS)
#define BLOCK (16 * WARPS)
#define SMALLEST 1.1754943508222875e-38f
#define EPSILON 1e-5f
#ifdef __CUDACC__
#define UNROLL _Pragma("unroll")
#else
#define UNROLL
#endif

struct Lane {
    u32 id, warp, g, j;
    // The h-th of the two rows a lane holds, counted from the workgroup's first vertex.
    FN u32 row(u32 h) const { return 16 * warp + g + 8 * h; }
};
FN Lane lane_of(const Place& place) { return {place.inside.x, place.inside.x / 32, place.inside.x % 32 / 4, place.inside.x % 4}; }

template <class T> FN run<T> whole(const Buffer& buffer) {
    run<T> r;
    r.element = (Element<T, sizeof(T)>*)buffer.data;
    r.count = (u32)(buffer.bytes / sizeof(T));
    return r;
}

// Eight 16-bit floats, which a lane reads and writes at once.
typedef vec<u32, 4> Eight;
// A lane's part of a 16 by 16 block of 16-bit floats, two in each: (rows 0 to 7, columns 0 to 7), (0 to 7, 8 to 15),
// (8 to 15, 0 to 7), (8 to 15, 8 to 15).
struct Part { u32 at[4]; };
// A lane's part of 16 rows by 8 columns of sums: row g, columns 2j and 2j + 1, then row g + 8.
struct Sums { f32 at[4]; };

FN f32 low(u32 two) { f16 h; h.bits = (unsigned short)two; return h; }
FN f32 high(u32 two) { f16 h; h.bits = (unsigned short)(two >> 16); return h; }
FN u32 packed(f32 a, f32 b) { return (u32)half(a).bits | (u32)half(b).bits << 16; }

// ---- What only the lanes of a warp together can do
#ifdef __CUDACC__
// Four 8 by 8 blocks of what the workgroup shares. Lane 8m + r says where row r of block m is; a lane gets columns 2j and
// 2j + 1 of row g of each.
FN Part load_rows(const Eight* row, Lane) {
    Part p;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(p.at[0]), "=r"(p.at[1]), "=r"(p.at[2]), "=r"(p.at[3])
                 : "r"((u32)__cvta_generic_to_shared(row)));
    return p;
}
// Adds to 16 rows by 8 columns of sums the product of states and weights.
FN void multiply_add(Sums& s, const Part& x, u32 w0, u32 w1, Lane) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(s.at[0]), "+f"(s.at[1]), "+f"(s.at[2]), "+f"(s.at[3])
                 : "r"(x.at[0]), "r"(x.at[2]), "r"(x.at[1]), "r"(x.at[3]), "r"(w0), "r"(w1));
}
FN f32 of_lane(f32 x, u32 apart, Lane) { return __shfl_xor_sync(0xffffffffu, x, apart); }
#else
// The lanes take turns, so each shows the others what it has and waits before it reads theirs, and again before anyone
// shows something new.
static thread_local const u32* shown_rows[256];
static thread_local Part shown_states[256];
static thread_local u32 shown_weights[256][2];
static thread_local f32 shown_number[256];
inline Part load_rows(const Eight* row, Lane lane) {
    shown_rows[lane.id] = &row->x;
    wait_for_all();
    Part p;
    for (u32 m = 0; m < 4; m++) p.at[m] = shown_rows[32 * lane.warp + 8 * m + lane.g][lane.j];
    wait_for_all();
    return p;
}
inline void multiply_add(Sums& s, const Part& x, u32 w0, u32 w1, Lane lane) {
    shown_states[lane.id] = x;
    shown_weights[lane.id][0] = w0;
    shown_weights[lane.id][1] = w1;
    wait_for_all();
    const u32 warp = 32 * lane.warp;
    for (u32 i = 0; i < 4; i++) {
        const u32 r = lane.g + i / 2 * 8, n = 2 * lane.j + i % 2;
        for (u32 k = 0; k < 16; k++) {
            const u32 a = shown_states[warp + 4 * (r % 8) + k % 8 / 2].at[r / 8 * 2 + k / 8];
            const u32 b = shown_weights[warp + 4 * n + k % 8 / 2][k / 8];
            s.at[i] += k % 2 ? high(a) * high(b) : low(a) * low(b);
        }
    }
    wait_for_all();
}
inline f32 of_lane(f32 x, u32 apart, Lane lane) {
    shown_number[lane.id] = x;
    wait_for_all();
    const f32 other = shown_number[lane.id ^ apart];
    wait_for_all();
    return other;
}
#endif

// ---- Tiles, for the workgroup to share: N rows of K numbers. For weights a row is an output, for states a vertex.
template <int K, int N> struct Tile {
    Eight eight[N][K / 8];
    static constexpr u32 COUNT = N * (K / 8);
    // Rows are twisted against each other, or the lanes that read a block at once would get in each other's way.
    FN Eight& at(u32 row, u32 i) { return eight[INDEX(row, N)][INDEX(i ^ row / (64 / K) % (K / 8), K / 8)]; }
    FN Part part(u32 n16, u32 k16, Lane lane) {
        const u32 m = lane.id % 32 / 8;
        return load_rows(&at(16 * n16 + m / 2 * 8 + lane.id % 8, 2 * k16 + m % 2), lane);
    }
    // Each lane brings its share. A barrier must follow.
    FN u32 fetch(const run<Eight>& from, u32 first, Lane lane) {
        UNROLL for (u32 i = lane.id; i < COUNT; i += LANES) at(i / (K / 8), i % (K / 8)) = ::at(from, first + i);
        return first + COUNT;
    }
};

// Adds what a tile of weights makes of K numbers of each vertex to N sums.
template <int K, int N> FN void add(Sums* sums, const Part* x, Tile<K, N>& weights, Lane lane) {
    UNROLL for (u32 n = 0; n < N / 16; n++) {
        UNROLL for (u32 k = 0; k < K / 16; k++) {
            const Part w = weights.part(n, k, lane);
            multiply_add(sums[2 * n], x[k], w.at[0], w.at[1], lane);
            multiply_add(sums[2 * n + 1], x[k], w.at[2], w.at[3], lane);
        }
    }
}

// A layer from the whole state to the whole state, whose 96 numbers go as 64 and 32.
struct Square {
    Tile<64, 64> aa;
    Tile<32, 64> ba;
    Tile<64, 32> ab;
    Tile<32, 32> bb;
    FN void fetch(const run<Eight>& from, u32 first, Lane lane) {
        first = aa.fetch(from, first, lane);
        first = ba.fetch(from, first, lane);
        first = ab.fetch(from, first, lane);
        bb.fetch(from, first, lane);
    }
    FN void add_to(Sums* sums, const Part* x, Lane lane) {
        add(sums, x, aa, lane);
        add(sums, x + 4, ba, lane);
        add(sums + 8, x, ab, lane);
        add(sums + 8, x + 4, bb, lane);
    }
};

// The numbers of the vector at [first] that belong to a lane's sums, for both of its rows.
FN Sums numbers_for(const run<vec<f32, 2>>& numbers, u32 first, u32 block, Lane lane) {
    const vec<f32, 2> two = at(numbers, first / 2 + 4 * block + lane.j);
    return {{two.x, two.y, two.x, two.y}};
}
template <int N> FN void start(Sums* sums, const run<vec<f32, 2>>& numbers, u32 bias, Lane lane) {
    UNROLL for (u32 b = 0; b < N / 8; b++) sums[b] = numbers_for(numbers, bias, b, lane);
}
template <int N> FN void pack(Part* x, const Sums* s) {
    UNROLL for (u32 q = 0; q < N / 16; q++) {
        x[q].at[0] = packed(s[2 * q].at[0], s[2 * q].at[1]);
        x[q].at[1] = packed(s[2 * q + 1].at[0], s[2 * q + 1].at[1]);
        x[q].at[2] = packed(s[2 * q].at[2], s[2 * q].at[3]);
        x[q].at[3] = packed(s[2 * q + 1].at[2], s[2 * q + 1].at[3]);
    }
}
template <int N, class F> FN void each(Sums* s, F f) {
    UNROLL for (u32 b = 0; b < N / 8; b++) { UNROLL for (u32 i = 0; i < 4; i++) s[b].at[i] = f(s[b].at[i]); }
}
struct Silu { FN f32 operator()(f32 x) const { return x / (1.f + exponential(-x)); } };
struct Gelu { FN f32 operator()(f32 x) const { return 0.5f * x * (1.f + MATH(erf)(x * 0.7071067811865476f)); } };

// Gives every vertex's state zero mean and unit variance.
FN void normalise(Sums* s, Lane lane) {
    UNROLL for (u32 h = 0; h < 2; h++) {
        f32 mean = 0.f, variance = 0.f;
        UNROLL for (u32 b = 0; b < 12; b++) mean += s[b].at[2 * h] + s[b].at[2 * h + 1];
        mean += of_lane(mean, 1, lane);
        mean += of_lane(mean, 2, lane);
        mean *= 1.f / 96.f;
        UNROLL for (u32 b = 0; b < 12; b++) {
            f32 &x = s[b].at[2 * h], &y = s[b].at[2 * h + 1];
            x -= mean;
            y -= mean;
            variance += x * x + y * y;
        }
        variance += of_lane(variance, 1, lane);
        variance += of_lane(variance, 2, lane);
        const f32 scale = 1.f / squares_root(variance * (1.f / 96.f) + EPSILON);
        UNROLL for (u32 b = 0; b < 12; b++) {
            s[b].at[2 * h] *= scale;
            s[b].at[2 * h + 1] *= scale;
        }
    }
}

// The workgroup's states in the order they have in main memory. What a lane holds of them lies in pieces of four bytes on
// two rows, and the card's memory takes 32 bytes at a time: written from there, every piece would be a half it has to
// fill up first. So the lanes first put the states here, and then each writes sixteen bytes next to its neighbours'. Triton
// does the same for NeDO. A row has room for eight numbers more than a state, so that no two lanes use a bank at once.
struct Sorted {
    vec<u32, 4> row[BLOCK][13];
    FN void store(const run<Eight>& to, u32 first, const Sums* s, Lane lane) {
        UNROLL for (u32 b = 0; b < 12; b++) {
            UNROLL for (u32 h = 0; h < 2; h++) {
                ::at(row[INDEX(lane.row(h), BLOCK)][b], lane.j) = packed(s[b].at[2 * h], s[b].at[2 * h + 1]);
            }
        }
        wait_for_all();
        UNROLL for (u32 i = lane.id; i < 12 * BLOCK; i += LANES) ::at(to, 12 * first + i) = row[INDEX(i / 12, BLOCK)][i % 12];
        wait_for_all();
    }
};

struct Adding { FN f32 operator()(f32 a, f32 b) const { return a + b; } };
struct Largest { FN f32 operator()(f32 a, f32 b) const { return most(a, b); } };
// What every lane's x comes to, for every lane. [by_warp] is shared.
template <class F> FN f32 altogether(f32 x, F both, f32* by_warp, Lane lane) {
    UNROLL for (u32 apart = 1; apart < 32; apart *= 2) x = both(x, of_lane(x, apart, lane));
    if (lane.id % 32 == 0) by_warp[lane.warp] = x;
    wait_for_all();
    x = by_warp[0];
    UNROLL for (u32 warp = 1; warp < WARPS; warp++) x = both(x, by_warp[warp]);
    wait_for_all();
    return x;
}

typedef unsigned long long u64;
// How many parts the first program describes, from the buffer it writes: three numbers a part, and four more.
FN u32 parts_of(const run<f32>& stat) { return (stat.count - 4) / 3; }
#ifdef __CUDACC__
FN void add_whole(u64& sum, u64 x) { atomicAdd(&sum, x); }
#else
inline void add_whole(u64& sum, u64 x) { __atomic_fetch_add(&sum, x, __ATOMIC_RELAXED); }
#endif
// Sums over all vertices are kept as whole numbers of this size, so that they do not depend on who comes first.
#define POOL_SCALE 4294967296.f

#if defined(FUSED_REDUCE)
// How many vertices a part is, as Fused.kt has it: as few as leave no more than 256 parts.
FN u32 rows_of(u32 cloth) {
    u32 rows = 64;
    while (256ull * rows < cloth) rows *= 2;
    return rows;
}
// Leaves out pinned vertices, and describes the gradients of each part's vertices: the peak, the squares over the peak's, and how many are free.
WORKGROUP f32 by_warp[WARPS];
FN void fused_reduce(const Buffers& buffers, Place place) {
    const Lane lane = lane_of(place);
    const u32 cloth = at(whole<u32>(buffers.buffer[0]), 0), part = place.group.x;
    const auto gradient = whole<f32>(buffers.buffer[1]);
    const auto pinned = whole<u32>(buffers.buffer[2]);
    const auto state = whole<f32>(buffers.buffer[3]);
    const auto raw = whole<f32>(buffers.buffer[4]);
    const auto stat = whole<f32>(buffers.buffer[5]);
    const u32 parts = parts_of(stat);
    const auto pool = whole<u64>(buffers.buffer[6]);
    const f32 log_reach = at(whole<f32>(buffers.buffer[0]), LOG_REACH);
    f32 peak = 0.f, free = 0.f, squares = 0.f;
    const u32 rows = rows_of(cloth);
    for (u32 v = part * rows + lane.id; v < (part + 1) * rows && v < cloth; v += LANES) {
        const bool moves = at(pinned, v) == 0;
        free += moves ? 1.f : 0.f;
        UNROLL for (u32 axis = 0; axis < 3; axis++) {
            const f32 g = moves ? at(gradient, 3 * v + axis) : 0.f;
            at(raw, 3 * v + axis) = g;
            peak = most(peak, size_of(g));
        }
    }
    peak = altogether(peak, Largest(), by_warp, lane);
    const f32 by = 1.f / (peak > 0.f ? peak : 1.f);
    for (u32 v = part * rows + lane.id; v < (part + 1) * rows && v < cloth; v += LANES) {
        UNROLL for (u32 axis = 0; axis < 3; axis++) {
            const f32 g = at(raw, 3 * v + axis) * by;
            squares += g * g;
        }
    }
    squares = altogether(squares, Adding(), by_warp, lane);
    free = altogether(free, Adding(), by_warp, lane);
    if (lane.id == 0) {
        at(stat, part) = peak;
        at(stat, parts + part) = squares;
        at(stat, 2 * parts + part) = free;
    }
    if (part == 0) {
        at(pool, lane.id) = 0;
        // The other programs read the step scale here, since the last of them changes it while others of its workgroups still read.
        if (lane.id < 3) at(stat, 3 * parts + lane.id) = least(at(state, lane.id), log_reach);
    }
}

#elif defined(FUSED_ENCODE)
WORKGROUP union { f32 by_warp[WARPS]; struct { Tile<16, 64> a; Tile<16, 32> b; } first; Square second; Sorted sorted; } shared;
FN void fused_encode(const Buffers& buffers, Place place) {
    const Lane lane = lane_of(place);
    const u32 cloth = at(whole<u32>(buffers.buffer[0]), 0), first = place.group.x * BLOCK;
    const auto raw = whole<f32>(buffers.buffer[1]);
    const auto last_gradient = whole<f32>(buffers.buffer[2]);
    const auto last_update = whole<f32>(buffers.buffer[3]);
    const auto pinned = whole<u32>(buffers.buffer[4]);
    const auto stat = whole<f32>(buffers.buffer[5]);
    const u32 parts = parts_of(stat);
    const auto weights = whole<Eight>(buffers.buffer[6]);
    const auto numbers = whole<vec<f32, 2>>(buffers.buffer[7]);
    const auto states = whole<Eight>(buffers.buffer[8]);
    const auto normal = whole<Eight>(buffers.buffer[9]);
    const auto state = whole<f32>(buffers.buffer[10]);

    f32 peak = 0.f, squares = 0.f, free = 0.f;
    for (u32 p = lane.id; p < parts; p += LANES) peak = most(peak, at(stat, p));
    peak = altogether(peak, Largest(), shared.by_warp, lane);
    for (u32 p = lane.id; p < parts; p += LANES) {
        const f32 ratio = at(stat, p) / (peak > 0.f ? peak : 1.f);
        squares += at(stat, parts + p) * ratio * ratio;
        free += at(stat, 2 * parts + p);
    }
    squares = altogether(squares, Adding(), shared.by_warp, lane);
    free = altogether(free, Adding(), shared.by_warp, lane);
    const f32 rms = most(peak * squares_root(most(squares / most(3.f * free, 1.f), SMALLEST)), SMALLEST);
    if (place.group.x == 0 && lane.id == 0) {
        at(state, 3) = peak;
        at(state, 4) = rms;
    }

    shared.first.b.fetch(weights, shared.first.a.fetch(weights, ENCODER_FIRST, lane), lane);
    wait_for_all();
    // Nine numbers of a vertex: its gradient, the one before and the step before. The matrix cores read sixteen.
    f32 seen[2][4];
    UNROLL for (u32 h = 0; h < 2; h++) {
        const u32 v = first + lane.row(h);
        const bool moves = v < cloth && at(pinned, least(v, cloth - 1)) == 0;
        UNROLL for (u32 i = 0; i < 4; i++) {
            const u32 column = 2 * lane.j + i % 2 + i / 2 * 8, axis = column % 3;
            f32 x = 0.f;
            if (moves && column < 9) {
                x = column < 3 ? at(raw, 3 * v + axis) : column < 6 ? at(last_gradient, 3 * v + axis) : at(last_update, 3 * v + axis);
                x = x / (column < 6 ? rms : most(exponential(at(stat, 3 * parts + axis)), SMALLEST));
            }
            seen[h][i] = 10.f * tangent_h(x * 0.1f);
        }
    }
    const Part x = {{packed(seen[0][0], seen[0][1]), packed(seen[0][2], seen[0][3]), packed(seen[1][0], seen[1][1]), packed(seen[1][2], seen[1][3])}};
    Sums s[12];
    start<96>(s, numbers, ENCODER_FIRST_BIAS, lane);
    add(s, &x, shared.first.a, lane);
    add(s + 8, &x, shared.first.b, lane);
    each<96>(s, Silu());
    Part inner[6];
    pack<96>(inner, s);
    wait_for_all();
    shared.second.fetch(weights, ENCODER_SECOND, lane);
    wait_for_all();
    start<96>(s, numbers, ENCODER_SECOND_BIAS, lane);
    shared.second.add_to(s, inner, lane);
    wait_for_all();
    shared.sorted.store(states, first, s, lane);
    normalise(s, lane);
    UNROLL for (u32 b = 0; b < 12; b++) {
        const Sums gamma = numbers_for(numbers, NORM_SCALE, b, lane), beta = numbers_for(numbers, NORM_SHIFT, b, lane);
        UNROLL for (u32 i = 0; i < 4; i++) s[b].at[i] = s[b].at[i] * gamma.at[i] + beta.at[i];
    }
    wait_for_all();
    shared.sorted.store(normal, first, s, lane);
}

#elif defined(FUSED_UPDATE)
struct States {
    Tile<64, BLOCK> a;
    Tile<32, BLOCK> b;
    FN void put(u32 row, u32 i, Eight eight) { if (i < 8) a.at(row, i) = eight; else b.at(row, i - 8) = eight; }
    FN Part part(u32 q, Lane lane) { return q < 4 ? a.part(lane.warp, q, lane) : b.part(lane.warp, q - 4, lane); }
};
WORKGROUP union {
    struct { States heard, own; } states;
    Square square;
    struct { Tile<64, 64> widen_a; Tile<32, 64> widen_b; Tile<64, 64> narrow_a; Tile<64, 32> narrow_b; } middle;
    f32 pooled[WARPS][96];
    struct { Tile<64, 16> a; Tile<32, 16> b; } last;
} shared;
FN void fused_update(const Buffers& buffers, Place place) {
    const Lane lane = lane_of(place);
    const u32 cloth = at(whole<u32>(buffers.buffer[0]), 0), first = place.group.x * BLOCK;
    const auto neighbours = whole<u32>(buffers.buffer[1]);
    const auto most_neighbours = whole<u32>(buffers.buffer[2]);
    const auto inverse_degree = whole<f32>(buffers.buffer[3]);
    const u32 padded = inverse_degree.count;
    const auto states = whole<Eight>(buffers.buffer[4]);
    const auto normal = whole<Eight>(buffers.buffer[5]);
    const auto weights = whole<Eight>(buffers.buffer[6]);
    const auto numbers = whole<vec<f32, 2>>(buffers.buffer[7]);
    const auto pool = whole<u64>(buffers.buffer[8]);
    const auto direction = whole<f32>(buffers.buffer[9]);

    // A lane adds up three times eight numbers of its two vertices, its own state's first and then each neighbour's.
    f32 sum[2][3][8];
    UNROLL for (u32 h = 0; h < 2; h++) { UNROLL for (u32 i = 0; i < 3; i++) { UNROLL for (u32 n = 0; n < 8; n++) sum[h][i][n] = 0.f; } }
    const u32 slots = at(most_neighbours, place.group.x);
    for (u32 slot = 0; slot <= slots; slot++) {
        Eight eight[2][3];
        UNROLL for (u32 h = 0; h < 2; h++) {
            const u32 v = first + lane.row(h), from = slot == 0 ? v : at(neighbours, (slot - 1) * padded + v);
            UNROLL for (u32 i = 0; i < 3; i++) eight[h][i] = from < cloth ? at(normal, 12 * from + 4 * i + lane.j) : Eight{0, 0, 0, 0};
        }
        UNROLL for (u32 h = 0; h < 2; h++) {
            UNROLL for (u32 i = 0; i < 3; i++) {
                UNROLL for (u32 n = 0; n < 8; n++) {
                    const u32 two = at(eight[h][i], n / 2);
                    sum[h][i][n] += n % 2 ? high(two) : low(two);
                }
            }
        }
    }
    UNROLL for (u32 h = 0; h < 2; h++) {
        const f32 inverse = at(inverse_degree, first + lane.row(h));
        UNROLL for (u32 i = 0; i < 3; i++) {
            const f32* s = sum[h][i];
            shared.states.heard.put(lane.row(h), 4 * i + lane.j, {
                packed(s[0] * inverse, s[1] * inverse), packed(s[2] * inverse, s[3] * inverse),
                packed(s[4] * inverse, s[5] * inverse), packed(s[6] * inverse, s[7] * inverse)});
            shared.states.own.put(lane.row(h), 4 * i + lane.j, at(states, 12 * (first + lane.row(h)) + 4 * i + lane.j));
        }
    }
    wait_for_all();
    Part x[6];
    Sums s[12];
    UNROLL for (u32 q = 0; q < 6; q++) {
        x[q] = shared.states.heard.part(q, lane);
        const Part own = shared.states.own.part(q, lane);
        UNROLL for (u32 b = 0; b < 2; b++) {
            const Sums bias = numbers_for(numbers, PROJECTION_BIAS, 2 * q + b, lane);
            s[2 * q + b] = {{low(own.at[b]) + bias.at[0], high(own.at[b]) + bias.at[1], low(own.at[2 + b]) + bias.at[2], high(own.at[2 + b]) + bias.at[3]}};
        }
    }
    wait_for_all();
    shared.square.fetch(weights, PROJECTION, lane);
    wait_for_all();
    shared.square.add_to(s, x, lane);

    Sums n[12];
    UNROLL for (u32 b = 0; b < 12; b++) n[b] = s[b];
    normalise(n, lane);
    pack<96>(x, n);
    UNROLL for (u32 b = 0; b < 12; b++) {
        const Sums bias = numbers_for(numbers, NARROW_BIAS, b, lane);
        UNROLL for (u32 i = 0; i < 4; i++) s[b].at[i] += bias.at[i];
    }
    // The wide middle, 64 of its 384 numbers at a time, which never lies there whole.
    for (u32 chunk = 0; chunk < 6; chunk++) {
        wait_for_all();
        u32 from = MIDDLE + chunk * (sizeof(shared.middle) / sizeof(Eight));
        from = shared.middle.widen_a.fetch(weights, from, lane);
        from = shared.middle.widen_b.fetch(weights, from, lane);
        from = shared.middle.narrow_a.fetch(weights, from, lane);
        shared.middle.narrow_b.fetch(weights, from, lane);
        wait_for_all();
        Sums t[8];
        start<64>(t, numbers, WIDEN_BIAS + 64 * chunk, lane);
        add(t, x, shared.middle.widen_a, lane);
        add(t, x + 4, shared.middle.widen_b, lane);
        each<64>(t, Gelu());
        Part bent[4];
        pack<64>(bent, t);
        add(s, bent, shared.middle.narrow_a, lane);
        add(s + 8, bent, shared.middle.narrow_b, lane);
    }
    normalise(s, lane);
    pack<96>(x, s);

    wait_for_all();
    UNROLL for (u32 b = 0; b < 12; b++) {
        UNROLL for (u32 i = 0; i < 2; i++) {
            f32 total = (first + lane.row(0) < cloth ? s[b].at[i] : 0.f) + (first + lane.row(1) < cloth ? s[b].at[2 + i] : 0.f);
            UNROLL for (u32 apart = 4; apart < 32; apart *= 2) total += of_lane(total, apart, lane);
            if (lane.g == 0) shared.pooled[lane.warp][8 * b + 2 * lane.j + i] = total;
        }
    }
    wait_for_all();
    UNROLL for (u32 k = lane.id; k < 96; k += LANES) {
        f32 total = 0.f;
        UNROLL for (u32 warp = 0; warp < WARPS; warp++) total += shared.pooled[warp][k];
        add_whole(at(pool, k), (u64)(long long)(total * POOL_SCALE));
    }
    wait_for_all();
    shared.square.fetch(weights, HEAD_FIRST, lane);
    wait_for_all();
    start<96>(s, numbers, HEAD_FIRST_BIAS, lane);
    shared.square.add_to(s, x, lane);
    each<96>(s, Silu());
    pack<96>(x, s);
    wait_for_all();
    shared.last.b.fetch(weights, shared.last.a.fetch(weights, HEAD_SECOND, lane), lane);
    wait_for_all();
    start<16>(s, numbers, HEAD_SECOND_BIAS, lane);
    add(s, x, shared.last.a, lane);
    add(s, x + 4, shared.last.b, lane);
    if (lane.j < 2) {
        UNROLL for (u32 i = 0; i < 4; i++) at(direction, 4 * (first + lane.row(i / 2)) + 2 * lane.j + i % 2) = tangent_h(s[0].at[i]);
    }
}

#elif defined(FUSED_FINISH)
// Moves the step scale by what the whole cloth's mean state says, and writes the step.
WORKGROUP f32 held[128];
WORKGROUP f32 by_warp[WARPS];
FN void fused_finish(const Buffers& buffers, Place place) {
    const Lane lane = lane_of(place);
    const u32 cloth = at(whole<u32>(buffers.buffer[0]), 0), n = lane.id;
    const auto pool = whole<u64>(buffers.buffer[1]);
    const auto direction = whole<f32>(buffers.buffer[2]);
    const auto stat = whole<f32>(buffers.buffer[3]);
    const u32 parts = parts_of(stat);
    const auto numbers = whole<f32>(buffers.buffer[4]);
    const auto raw = whole<f32>(buffers.buffer[5]);
    // While its second number is not zero nothing moves, and the optimizer's memory stays as it is.
    const bool remembers = at(whole<u32>(buffers.buffer[6]), 1) == 0;
    const auto state = whole<f32>(buffers.buffer[7]);
    const auto update = whole<f32>(buffers.buffer[8]);
    const auto last_update = whole<f32>(buffers.buffer[9]);
    const auto last_gradient = whole<f32>(buffers.buffer[10]);

    held[n] = (f32)(long long)at(pool, n) * (1.f / POOL_SCALE) / (f32)cloth;
    wait_for_all();
    f32 y = at(numbers, SCALE_FIRST_BIAS + n);
    UNROLL for (u32 k = 0; k < 96; k++) y += held[k] * at(numbers, SCALE_FIRST + 128 * k + n);
    y = Silu()(y);
    f32 scale[3];
    UNROLL for (u32 axis = 0; axis < 3; axis++) {
        const f32 z = altogether(y * at(numbers, SCALE_SECOND + 4 * n + axis), Adding(), by_warp, lane) + at(numbers, SCALE_SECOND_BIAS + axis);
        const f32 moved = most(at(stat, 3 * parts + axis) + (2.f * tangent_h(z * 0.5f) - 1.f), MIN_LOG_SCALE);
        if (remembers && place.group.x == 0 && n == axis) at(state, axis) = moved;
        scale[axis] = exponential(remembers ? moved : at(stat, 3 * parts + axis));
    }
    UNROLL for (u32 v = place.group.x * 512 + n; v < (place.group.x + 1) * 512; v += LANES) {
        if (v >= cloth) break;
        UNROLL for (u32 axis = 0; axis < 3; axis++) {
            const u32 i = 3 * v + axis;
            const f32 step = scale[axis] * at(direction, 4 * v + axis);
            at(update, i) = step;
            if (remembers) {
                at(last_update, i) = step;
                at(last_gradient, i) = at(raw, i);
            }
        }
    }
}
#endif
