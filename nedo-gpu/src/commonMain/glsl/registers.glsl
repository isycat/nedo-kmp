// What encode.comp and update.comp share: the learned optimizer's network where matrix cores can hand one layer's results
// to the next in registers, as VK_NV_cooperative_matrix2 allows and as the fused kernels of the NeDO reference do it
// (`nedo/nn/fused.py`, Apache 2.0, see third-party/nedo). WGSL has no words for that, so these two programs are GLSL, made
// into SPIR-V ahead of time: see tools/spirv/README.md. network.wgsl and `MatrixLayers` are the same network for GPUs with
// plain cooperative matrices, where every layer's results go through the memory a workgroup shares.
//
// A workgroup works on BLOCK vertices. Each subgroup has SIDE of them, a row of its matrices each. A subgroup of fewer
// than 32 invocations, as on the processor, makes for more subgroups than that takes: those do the work of another again.
#pragma use_vulkan_memory_model
#extension GL_KHR_cooperative_matrix : require
#extension GL_NV_cooperative_matrix2 : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_control_flow_attributes : require

const uint LANES = 128;
layout(local_size_x = 128) in;

const uint WIDTH = 96;
// Rows and columns of the matrices. Processors have them of 8 by 8, and Mesa up to 26.3 gets reductions of larger ones wrong.
#ifndef SIDE
#define SIDE 16
#endif
const uint BLOCK = 64;
const uint TEAMS = BLOCK / SIDE;
// Vectors in a row of a matrix of 16-bit floats, and in one of 32-bit floats.
const uint EIGHTS = SIDE / 8;
const uint FOURS = SIDE / 4;
// Matrices as wide as the state, and as a part of the wide middle.
const uint ALL = WIDTH / SIDE;
const uint PART = 64 / SIDE;
const float TINY = 1.17549435e-38;

#define States coopmat<float16_t, gl_ScopeSubgroup, SIDE, SIDE, gl_MatrixUseA>
#define Weights coopmat<float16_t, gl_ScopeSubgroup, SIDE, SIDE, gl_MatrixUseB>
#define Sums coopmat<float, gl_ScopeSubgroup, SIDE, SIDE, gl_MatrixUseAccumulator>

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
    [[unroll]] for (uint i = gl_LocalInvocationIndex; i < SIDE * (size) / 4; i += LANES) \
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

#define TAKE(x, sums, blocks) [[unroll]] for (uint b = 0; b < (blocks); b++) x[b] = States(sums[b]);
#define EACH(sums, blocks, f) [[unroll]] for (uint b = 0; b < (blocks); b++) coopMatPerElementNV(sums[b], sums[b], f);

float silu_of(const in uint row, const in uint column, const in float x) { return x / (1.0 + exp(-x)); }
float added(const in float a, const in float b) { return a + b; }
float square_added(const in uint row, const in uint column, const in float sum, const in float x) { return sum + x * x; }
float gain(const in uint row, const in uint column, const in float squares) {
    return inversesqrt(squares / float(WIDTH) + 1e-5);
}
float times(const in uint row, const in uint column, const in float x, const in float by) { return x * by; }

// Gives every vertex's state zero mean and unit variance. The trained scale and shift that follow are part of the weights
// and the bias of the layer that comes next.
#define NORMALISE(s) { \
    Sums some = s[0]; \
    [[unroll]] for (uint b = 1; b < ALL; b++) some = some + s[b]; \
    Sums mean; \
    coopMatReduceNV(mean, some, gl_CooperativeMatrixReduceRowNV, added); \
    mean = mean * (1.0 / float(WIDTH)); \
    some = Sums(0.0); \
    [[unroll]] for (uint b = 0; b < ALL; b++) { \
        s[b] = s[b] - mean; \
        coopMatPerElementNV(some, some, square_added, s[b]); \
    } \
    Sums by; \
    coopMatReduceNV(by, some, gl_CooperativeMatrixReduceRowNV, added); \
    coopMatPerElementNV(by, by, gain); \
    [[unroll]] for (uint b = 0; b < ALL; b++) coopMatPerElementNV(s[b], s[b], times, by); \
}
