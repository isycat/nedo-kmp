// What encode.comp and update.comp share: the learned optimizer's network where matrix cores can hand one layer's results
// to the next in registers, as the fused kernels of the NeDO reference do it (`nedo/nn/fused.py`, Apache 2.0, see
// third-party/nedo). WGSL has no words for that, so these two programs are GLSL, made into SPIR-V ahead of time: see
// tools/spirv/README.md.
//
// WAY says with what: NVIDIA's VK_NV_cooperative_matrix2, the same operations in the extension of all makers,
// VK_EXT_cooperative_matrix_maintenance1, or VK_KHR_cooperative_matrix alone. That one can't give a layer's results to the
// next as they are, nor add up a row: they go through `held` there, and only for that.
//
// A workgroup works on BLOCK vertices. Each subgroup has ROWS of them, a row of its matrices each. A subgroup smaller than
// takes LANES up, as on the processor, makes for more subgroups than that takes: those do the work of another again.
#define NVIDIA 1
#define ANY_MAKER 2
#define PLAIN 3
#ifndef WAY
#define WAY NVIDIA
#endif
#pragma use_vulkan_memory_model
#extension GL_KHR_cooperative_matrix : require
#if WAY == NVIDIA
#extension GL_NV_cooperative_matrix2 : require
#define coopMatReduce coopMatReduceNV
#define coopMatPerElement coopMatPerElementNV
#define ALONG_ROWS gl_CooperativeMatrixReduceRowNV
#define ALONG_COLUMNS gl_CooperativeMatrixReduceColumnNV
#elif WAY == ANY_MAKER
#extension GL_EXT_cooperative_matrix_maintenance1 : require
#define coopMatReduce coopMatReduceEXT
#define coopMatPerElement coopMatPerElementEXT
#define ALONG_ROWS gl_CooperativeMatrixReduceRowEXT
#define ALONG_COLUMNS gl_CooperativeMatrixReduceColumnEXT
#endif
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_control_flow_attributes : require

const uint LANES = 128;
layout(local_size_x = 128) in;

const uint WIDTH = 96;
// Columns of the matrices, and of the weights' rows too. Processors have them of 8 by 8, and Mesa up to 26.3 gets reductions
// of larger ones wrong.
#ifndef SIDE
#define SIDE 16
#endif
// Vertices to a matrix: Intel's GPUs take 8 of them with 16 numbers each, those of other makers 16.
#ifndef ROWS
#define ROWS SIDE
#endif
const uint BLOCK = 64;
const uint TEAMS = BLOCK / ROWS;
// Vectors in a row of a matrix of 16-bit floats, and in one of 32-bit floats.
const uint EIGHTS = SIDE / 8;
const uint FOURS = SIDE / 4;
// Matrices as wide as the state, and as a part of the wide middle.
const uint ALL = WIDTH / SIDE;
const uint PART = 64 / SIDE;
const float TINY = 1.17549435e-38;

#define States coopmat<float16_t, gl_ScopeSubgroup, ROWS, SIDE, gl_MatrixUseA>
#define Weights coopmat<float16_t, gl_ScopeSubgroup, SIDE, SIDE, gl_MatrixUseB>
#define Sums coopmat<float, gl_ScopeSubgroup, ROWS, SIDE, gl_MatrixUseAccumulator>
#define HalfSums coopmat<float16_t, gl_ScopeSubgroup, ROWS, SIDE, gl_MatrixUseAccumulator>

// The first of the numbers in `SceneValue`, in their order.
layout(set = 0, binding = 0) uniform Scene { uint cloth, points, faces, hinges, stitches, stay_groups, run; };

// Eight 16-bit floats lie in each of these. A row of them has one left free after it: then no two of the rows that a
// subgroup reads at once start in the same bank of this memory.
shared uvec4 held[2048];
uint row_of(uint eights) { return eights + 1; }

uint vertices_from() { return gl_WorkGroupID.x * BLOCK; }
uint team() { return gl_SubgroupID % TEAMS; }

// Waits for the whole workgroup, and sees what it has put into `held`.
void meet() { barrier(); }

// Puts [rows] rows of [eights] vectors of the weights from [from] on into `held` at [to]. `meet` must follow.
#define FETCH(from, to, rows, eights) \
    [[unroll]] for (uint i = gl_LocalInvocationIndex; i < (rows) * (eights); i += LANES) \
        held[(to) + i + i / (eights)] = weights[(from) + i];

// Puts the [size] biases of a layer into `held` at [to], once for each row of a matrix: sums that start from them need no look
// at main memory for each of their numbers. `meet` must follow.
#define FETCH_BIASES(from, to, size) \
    [[unroll]] for (uint i = gl_LocalInvocationIndex; i < ROWS * (size) / 4; i += LANES) \
        held[(to) + i + i / ((size) / 4)] = floatBitsToUint(numbers[(from) / 4 + i % ((size) / 4)]);

// Block [b] of the [size] biases in `held` at [from].
#define BIASES(sums, b, from, size) \
    coopMatLoad(sums, held, (from) + FOURS * (b), (size) / 4 + 1, gl_CooperativeMatrixLayoutRowMajor);
#define START(sums, blocks, from, size) [[unroll]] for (uint b = 0; b < (blocks); b++) BIASES(sums[b], b, from, size)

// Adds to `sums`, [outputs] blocks, the products of [inputs] blocks of `x` with the weights in `held` at [from], whose rows
// are an output's each.
#define ADD(sums, outputs, x, inputs, from) \
    [[unroll]] for (uint o = 0; o < (outputs); o++) [[unroll]] for (uint i = 0; i < (inputs); i++) { \
        Weights w; \
        coopMatLoad(w, held, (from) + o * SIDE * row_of(EIGHTS * (inputs)) + EIGHTS * i, row_of(EIGHTS * (inputs)), gl_CooperativeMatrixLayoutColumnMajor); \
        sums[o] = coopMatMulAdd(x[i], w, sums[o]); \
    }

float silu_of(const in uint row, const in uint column, const in float x) { return x / (1.0 + exp(-x)); }
float added(const in float a, const in float b) { return a + b; }
float square_added(const in uint row, const in uint column, const in float sum, const in float x) { return sum + x * x; }
float gain(const in uint row, const in uint column, const in float squares) {
    return inversesqrt(squares / float(WIDTH) + 1e-5);
}
float times(const in uint row, const in uint column, const in float x, const in float by) { return x * by; }

// Puts [blocks] blocks of `sums` into `held` in 16 bits, one of its rows to a vertex, those of the workgroup from [at] on.
#define KEEP(sums, blocks, at) \
    if (counts()) [[unroll]] for (uint b = 0; b < (blocks); b++) { \
        const HalfSums half_sums = HalfSums(sums[b]); \
        coopMatStore(half_sums, held, (at) + team() * ROWS * row_of(EIGHTS * (blocks)) + EIGHTS * b, row_of(EIGHTS * (blocks)), \
            gl_CooperativeMatrixLayoutRowMajor); \
    }

// Whether this subgroup is not one of those that do another's work again. Where results go through `held`, one that lags
// behind must not write there.
bool counts() { return WAY != PLAIN || gl_SubgroupID < TEAMS; }

// Gives every vertex's state zero mean and unit variance. The trained scale and shift that follow are part of the weights
// and the bias of the layer that comes next.
//
// NORMALISE, and TAKE, which makes the sums of one layer what the next multiplies, work in `held` from [at] on where they can't
// do without, with room for SCRATCH vectors and for as many as KEEP fills. CLEAR makes sure nobody needs what lies there.
#if WAY == PLAIN
const uint SCRATCH = 2 * BLOCK * (FOURS + 1);
#define CLEAR meet();

// Waits for the subgroup, and sees what it has put into `held`.
void meet_team() {
    controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
}

#define TAKE(x, sums, blocks, at) \
    KEEP(sums, blocks, at) \
    meet_team(); \
    [[unroll]] for (uint b = 0; b < (blocks); b++) { \
        coopMatLoad(x[b], held, (at) + team() * ROWS * row_of(EIGHTS * (blocks)) + EIGHTS * b, row_of(EIGHTS * (blocks)), \
            gl_CooperativeMatrixLayoutRowMajor); \
    }

// An invocation has some of a matrix's numbers, and it isn't said which. Those of two matrices of a kind are the same.
#define EACH(sums, blocks, f) \
    [[unroll]] for (uint b = 0; b < (blocks); b++) { \
        [[unroll]] for (uint i = 0; i < sums[b].length(); i++) sums[b][i] = f(0, 0, sums[b][i]); \
    }

// From the sums of rows of numbers and of their squares, in pieces, to what to take from each number and what to multiply
// it with, as many times as a row of a matrix is long.
void level(uint at) {
    for (uint row = gl_SubgroupInvocationID; row < ROWS && counts(); row += gl_SubgroupSize) {
        const uint sums = at + (team() * ROWS + row) * (FOURS + 1), squares = sums + BLOCK * (FOURS + 1);
        vec4 sum = vec4(0), square = vec4(0);
        [[unroll]] for (uint i = 0; i < FOURS; i++) {
            sum += uintBitsToFloat(held[sums + i]);
            square += uintBitsToFloat(held[squares + i]);
        }
        const float mean = dot(sum, vec4(1)) / float(WIDTH);
        const float by = gain(0, 0, max(dot(square, vec4(1)) - float(WIDTH) * mean * mean, 0.0));
        [[unroll]] for (uint i = 0; i < FOURS; i++) {
            held[sums + i] = floatBitsToUint(vec4(mean));
            held[squares + i] = floatBitsToUint(vec4(by));
        }
    }
}

#define NORMALISE(s, at) { \
    const uint row_sums = (at) + team() * ROWS * (FOURS + 1), row_squares = row_sums + BLOCK * (FOURS + 1); \
    Sums some = s[0]; \
    Sums squares = Sums(0.0); \
    [[unroll]] for (uint b = 1; b < ALL; b++) some = some + s[b]; \
    [[unroll]] for (uint b = 0; b < ALL; b++) { \
        [[unroll]] for (uint i = 0; i < squares.length(); i++) squares[i] += s[b][i] * s[b][i]; \
    } \
    if (counts()) { \
        coopMatStore(some, held, row_sums, FOURS + 1, gl_CooperativeMatrixLayoutRowMajor); \
        coopMatStore(squares, held, row_squares, FOURS + 1, gl_CooperativeMatrixLayoutRowMajor); \
    } \
    meet_team(); \
    level(at); \
    meet_team(); \
    coopMatLoad(some, held, row_sums, FOURS + 1, gl_CooperativeMatrixLayoutRowMajor); \
    coopMatLoad(squares, held, row_squares, FOURS + 1, gl_CooperativeMatrixLayoutRowMajor); \
    [[unroll]] for (uint b = 0; b < ALL; b++) { \
        [[unroll]] for (uint i = 0; i < some.length(); i++) s[b][i] = (s[b][i] - some[i]) * squares[i]; \
    } \
}
#else
const uint SCRATCH = 0;
#define CLEAR
#define TAKE(x, sums, blocks, at) [[unroll]] for (uint b = 0; b < (blocks); b++) x[b] = States(sums[b]);
#define EACH(sums, blocks, f) [[unroll]] for (uint b = 0; b < (blocks); b++) coopMatPerElement(sums[b], sums[b], f);
#define NORMALISE(s, at) { \
    Sums some = s[0]; \
    [[unroll]] for (uint b = 1; b < ALL; b++) some = some + s[b]; \
    Sums mean; \
    coopMatReduce(mean, some, ALONG_ROWS, added); \
    mean = mean * (1.0 / float(WIDTH)); \
    some = Sums(0.0); \
    [[unroll]] for (uint b = 0; b < ALL; b++) { \
        s[b] = s[b] - mean; \
        coopMatPerElement(some, some, square_added, s[b]); \
    } \
    Sums by; \
    coopMatReduce(by, some, ALONG_ROWS, added); \
    coopMatPerElement(by, by, gain); \
    [[unroll]] for (uint b = 0; b < ALL; b++) coopMatPerElement(s[b], s[b], times, by); \
}
#endif
