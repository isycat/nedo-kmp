// What the translated programs are written with. The same text compiles with NVIDIA's compiler for a card and with a
// C++ compiler for the processor, where every index is checked.
#ifdef __CUDACC__
#define FN __device__ __forceinline__
#define WORKGROUP __shared__
#define INDEX(i, n) (i)
#else
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#define FN inline
#define WORKGROUP static thread_local
#define INDEX(i, n) checked((u32)(i), (u32)(n), __LINE__)
#endif

typedef unsigned int u32;
typedef int i32;
typedef float f32;

#ifndef __CUDACC__
static thread_local const char* running = "";
[[noreturn]] void outside(u32 i, u32 n, int line) {
    std::fprintf(stderr, "%s: index %u of %u, line %d\n", running, i, n, line);
    std::abort();
}
inline u32 checked(u32 i, u32 n, int line) {
    if (i >= n) outside(i, n, line);
    return i;
}
#endif

// ---- 16-bit floats: kept in 16 bits, worked in 32. For one sum, product or quotient that rounds the same.
struct f16 { unsigned short bits; FN operator f32() const; };
FN f16 half(f32 x) {
    f16 h;
#ifdef __CUDACC__
    asm("{ .reg .f16 t; cvt.rn.f16.f32 t, %1; mov.b16 %0, t; }" : "=h"(h.bits) : "f"(x));
#else
    h.bits = _cvtss_sh(x, 0);
#endif
    return h;
}
FN f16::operator f32() const {
    f32 x;
#ifdef __CUDACC__
    asm("{ .reg .f16 t; mov.b16 t, %1; cvt.f32.f16 %0, t; }" : "=f"(x) : "h"(bits));
#else
    x = _cvtsh_ss(bits);
#endif
    return x;
}

// ---- Conversions
template <class T> struct To;
template <> struct To<f32> {
    FN static f32 of(f32 x) { return x; }
    FN static f32 of(i32 x) { return (f32)x; }
    FN static f32 of(u32 x) { return (f32)x; }
    FN static f32 of(bool x) { return x ? 1.f : 0.f; }
    FN static f32 of(f16 x) { return (f32)x; }
};
template <> struct To<f16> {
    template <class S> FN static f16 of(S x) { return half(To<f32>::of(x)); }
    FN static f16 of(f16 x) { return x; }
};
template <> struct To<i32> {
    FN static i32 of(f32 x) {
#ifdef __CUDACC__
        i32 r;
        asm("cvt.rzi.s32.f32 %0, %1;" : "=r"(r) : "f"(x));
        return r;
#else
        return x != x ? 0 : x >= 2147483648.f ? 2147483647 : x <= -2147483648.f ? -2147483647 - 1 : (i32)x;
#endif
    }
    FN static i32 of(i32 x) { return x; }
    FN static i32 of(u32 x) { return (i32)x; }
    FN static i32 of(bool x) { return x; }
    FN static i32 of(f16 x) { return of((f32)x); }
};
template <> struct To<u32> {
    FN static u32 of(f32 x) {
#ifdef __CUDACC__
        u32 r;
        asm("cvt.rzi.u32.f32 %0, %1;" : "=r"(r) : "f"(x));
        return r;
#else
        return !(x > 0.f) ? 0u : x >= 4294967296.f ? 4294967295u : (u32)x;
#endif
    }
    FN static u32 of(i32 x) { return (u32)x; }
    FN static u32 of(u32 x) { return x; }
    FN static u32 of(bool x) { return x; }
    FN static u32 of(f16 x) { return of((f32)x); }
};
template <> struct To<bool> { template <class S> FN static bool of(S x) { return x != S(); } };

// ---- Vectors
template <class T, int N> struct vec;
template <class T> struct alignas(2 * sizeof(T)) vec<T, 2> { T x, y; };
template <class T> struct vec<T, 3> { T x, y, z; };
template <class T> struct alignas(4 * sizeof(T)) vec<T, 4> { T x, y, z, w; };
template <class T, int N> FN T& at(vec<T, N>& v, u32 i) { return (&v.x)[INDEX(i, N)]; }
template <class T, int N> FN const T& at(const vec<T, N>& v, u32 i) { return (&v.x)[INDEX(i, N)]; }

template <class T> FN vec<T, 2> splat2(T s) { return {s, s}; }
template <class T> FN vec<T, 3> splat3(T s) { return {s, s, s}; }
template <class T> FN vec<T, 4> splat4(T s) { return {s, s, s, s}; }

// f on one, two or three numbers, or on the parts of vectors.
template <class F, class T> FN auto map(F f, vec<T, 2> a) -> vec<decltype(f(a.x)), 2> { return {f(a.x), f(a.y)}; }
template <class F, class T> FN auto map(F f, vec<T, 3> a) -> vec<decltype(f(a.x)), 3> { return {f(a.x), f(a.y), f(a.z)}; }
template <class F, class T> FN auto map(F f, vec<T, 4> a) -> vec<decltype(f(a.x)), 4> {
    return {f(a.x), f(a.y), f(a.z), f(a.w)};
}
template <class F, class T, class S> FN auto map(F f, vec<T, 2> a, vec<S, 2> b) -> vec<decltype(f(a.x, b.x)), 2> {
    return {f(a.x, b.x), f(a.y, b.y)};
}
template <class F, class T, class S> FN auto map(F f, vec<T, 3> a, vec<S, 3> b) -> vec<decltype(f(a.x, b.x)), 3> {
    return {f(a.x, b.x), f(a.y, b.y), f(a.z, b.z)};
}
template <class F, class T, class S> FN auto map(F f, vec<T, 4> a, vec<S, 4> b) -> vec<decltype(f(a.x, b.x)), 4> {
    return {f(a.x, b.x), f(a.y, b.y), f(a.z, b.z), f(a.w, b.w)};
}
template <class T> FN vec<T, 2> like(vec<T, 2>, T s) { return {s, s}; }
template <class T> FN vec<T, 3> like(vec<T, 3>, T s) { return {s, s, s}; }
template <class T> FN vec<T, 4> like(vec<T, 4>, T s) { return {s, s, s, s}; }

template <class D, class S> FN D to(S x) { return To<D>::of(x); }
template <class D, class S> FN vec<D, 2> to(vec<S, 2> v) { return {To<D>::of(v.x), To<D>::of(v.y)}; }
template <class D, class S> FN vec<D, 3> to(vec<S, 3> v) { return {To<D>::of(v.x), To<D>::of(v.y), To<D>::of(v.z)}; }
template <class D, class S> FN vec<D, 4> to(vec<S, 4> v) {
    return {To<D>::of(v.x), To<D>::of(v.y), To<D>::of(v.z), To<D>::of(v.w)};
}
template <class D, class S> FN D bits(S x) {
    static_assert(sizeof(D) == sizeof(S), "a bitcast keeps the size");
    union Both { S s; D d; FN Both() {} } both;
    both.s = x;
    return both.d;
}

FN f32 whole_part(f32 a);

// ---- Arithmetic. Integers wrap around; dividing by zero gives the number itself, as WGSL has it.
FN f32 sum(f32 a, f32 b) { return a + b; }
FN f32 less(f32 a, f32 b) { return a - b; }
#ifdef LOOSE
// A card may round a product together with the sum it goes into, and a quotient or root less than exactly. Here each of
// them comes out up to one step of a float off, by chance, unless it is exact and leaves no remainder.
FN f32 loose(f32 a, f32 remainder) {
    static thread_local u32 dice = 12345u + (u32)(size_t)&dice;
    dice = dice * 1664525u + 1013904223u;
    if (remainder == 0.f || a == 0.f || a - a != 0.f) return a;
    u32 bits;
    memcpy(&bits, &a, 4);
    bits += (dice >> 16) % 3u - 1u;
    memcpy(&a, &bits, 4);
    return a;
}
FN f32 times(f32 a, f32 b) { const f32 c = a * b; return loose(c, std::fma(a, b, -c)); }
FN f32 over(f32 a, f32 b) { const f32 c = a / b; return loose(c, std::fma(c, b, -a)); }
#else
FN f32 times(f32 a, f32 b) { return a * b; }
FN f32 over(f32 a, f32 b) { return a / b; }
#endif
FN f16 sum(f16 a, f16 b) { return half((f32)a + (f32)b); }
FN f16 less(f16 a, f16 b) { return half((f32)a - (f32)b); }
FN f16 times(f16 a, f16 b) { return half((f32)a * (f32)b); }
FN f16 over(f16 a, f16 b) { return half((f32)a / (f32)b); }
FN u32 sum(u32 a, u32 b) { return a + b; }
FN u32 less(u32 a, u32 b) { return a - b; }
FN u32 times(u32 a, u32 b) { return a * b; }
FN u32 over(u32 a, u32 b) { return b == 0u ? a : a / b; }
FN f32 rest(f32 a, f32 b) { return a - b * whole_part(a / b); }
FN u32 rest(u32 a, u32 b) { return b == 0u ? 0u : a % b; }
FN i32 sum(i32 a, i32 b) { return (i32)((u32)a + (u32)b); }
FN i32 less(i32 a, i32 b) { return (i32)((u32)a - (u32)b); }
FN i32 times(i32 a, i32 b) { return (i32)((u32)a * (u32)b); }
FN bool undividable(i32 a, i32 b) { return b == 0 || (b == -1 && a == -2147483647 - 1); }
FN i32 dot_of_bytes(u32 a, u32 b) {
#ifdef __CUDACC__
    i32 r;
    asm("dp4a.s32.s32 %0, %1, %2, 0;" : "=r"(r) : "r"(a), "r"(b));
    return r;
#else
    i32 r = 0;
    for (int i = 0; i < 32; i += 8) r += (i32)(signed char)(a >> i) * (i32)(signed char)(b >> i);
    return r;
#endif
}
FN i32 over(i32 a, i32 b) { return undividable(a, b) ? a : a / b; }
FN i32 rest(i32 a, i32 b) { return undividable(a, b) ? 0 : a % b; }
FN u32 shifted_left(u32 a, u32 b) { return a << (b & 31u); }
FN i32 shifted_left(i32 a, u32 b) { return (i32)((u32)a << (b & 31u)); }
FN u32 shifted_right(u32 a, u32 b) { return a >> (b & 31u); }
FN i32 shifted_right(i32 a, u32 b) { return a >> (b & 31u); }
FN f32 negative(f32 a) { return -a; }
FN f16 negative(f16 a) { f16 h; h.bits = (unsigned short)(a.bits ^ 0x8000u); return h; }
FN i32 negative(i32 a) { return (i32)(0u - (u32)a); }
FN bool negated(bool a) { return !a; }
FN u32 flipped(u32 a) { return ~a; }
FN i32 flipped(i32 a) { return ~a; }
template <class T> FN T both(T a, T b) { return a & b; }
template <class T> FN T either(T a, T b) { return a | b; }
template <class T> FN T differing(T a, T b) { return a ^ b; }
template <class T> FN bool same(T a, T b) { return a == b; }
template <class T> FN bool unlike(T a, T b) { return a != b; }
template <class T> FN bool below(T a, T b) { return a < b; }
template <class T> FN bool upto(T a, T b) { return a <= b; }
template <class T> FN bool above(T a, T b) { return a > b; }
template <class T> FN bool from(T a, T b) { return a >= b; }

// ---- Functions of numbers
#ifdef __CUDACC__
#define MATH(name) ::name
#else
#define MATH(name) std::name
#endif
FN f32 least(f32 a, f32 b) { return MATH(fmin)(a, b); }
FN f32 most(f32 a, f32 b) { return MATH(fmax)(a, b); }
FN f16 least(f16 a, f16 b) { return half(least((f32)a, (f32)b)); }
FN f16 most(f16 a, f16 b) { return half(most((f32)a, (f32)b)); }
FN i32 least(i32 a, i32 b) { return a < b ? a : b; }
FN i32 most(i32 a, i32 b) { return a > b ? a : b; }
FN u32 least(u32 a, u32 b) { return a < b ? a : b; }
FN u32 most(u32 a, u32 b) { return a > b ? a : b; }
FN f32 size_of(f32 a) { return MATH(fabs)(a); }
FN i32 size_of(i32 a) { return a < 0 ? negative(a) : a; }
FN u32 size_of(u32 a) { return a; }
#ifdef LOOSE
FN f32 squares_root(f32 a) { const f32 c = std::sqrt(a); return loose(c, std::fma(c, c, -a)); }
FN f32 one_over_root(f32 a) { return over(1.f, squares_root(a)); }
#else
FN f32 squares_root(f32 a) { return MATH(sqrt)(a); }
FN f32 one_over_root(f32 a) { return 1.f / MATH(sqrt)(a); }
#endif
FN f32 exponential(f32 a) { return MATH(exp)(a); }
FN f32 exponential2(f32 a) { return MATH(exp2)(a); }
FN f32 logarithm(f32 a) { return MATH(log)(a); }
FN f32 logarithm2(f32 a) { return MATH(log2)(a); }
FN f32 power(f32 a, f32 b) { return MATH(pow)(a, b); }
FN f32 sine(f32 a) { return MATH(sin)(a); }
FN f32 cosine(f32 a) { return MATH(cos)(a); }
FN f32 tangent(f32 a) { return MATH(tan)(a); }
FN f32 tangent_h(f32 a) { return MATH(tanh)(a); }
FN f32 arc_sine(f32 a) { return MATH(asin)(a); }
FN f32 arc_cosine(f32 a) { return MATH(acos)(a); }
FN f32 arc_tangent(f32 a) { return MATH(atan)(a); }
FN f32 arc_tangent2(f32 a, f32 b) { return MATH(atan2)(a, b); }
FN f32 floor_of(f32 a) { return MATH(floor)(a); }
FN f32 ceiling_of(f32 a) { return MATH(ceil)(a); }
FN f32 whole_part(f32 a) { return MATH(trunc)(a); }
FN f32 nearest(f32 a) { return MATH(rint)(a); }
FN f32 fraction(f32 a) { return a - MATH(floor)(a); }
FN f32 sign_of(f32 a) { return a > 0.f ? 1.f : a < 0.f ? -1.f : 0.f; }
FN i32 sign_of(i32 a) { return a > 0 ? 1 : a < 0 ? -1 : 0; }

FN u32 ones(u32 a) {
#ifdef __CUDACC__
    return __popc(a);
#else
    return __builtin_popcount(a);
#endif
}

#define ON_ONE(name) \
    struct name##_each { template <class T> FN auto operator()(T a) const -> decltype(name(a)) { return name(a); } }; \
    template <class T, int N> FN auto name(vec<T, N> a) { return map(name##_each(), a); }
#define ON_TWO(name) \
    struct name##_each { \
        template <class T, class S> FN auto operator()(T a, S b) const -> decltype(name(a, b)) { return name(a, b); } \
    }; \
    template <class T, class S, int N> FN auto name(vec<T, N> a, vec<S, N> b) { return map(name##_each(), a, b); }
#define ON_TWO_OR_ONE(name) \
    ON_TWO(name) \
    template <class T, int N> FN auto name(vec<T, N> a, T b) { return map(name##_each(), a, like(a, b)); } \
    template <class T, int N> FN auto name(T a, vec<T, N> b) { return map(name##_each(), like(b, a), b); }
ON_TWO_OR_ONE(sum) ON_TWO_OR_ONE(less) ON_TWO_OR_ONE(times) ON_TWO_OR_ONE(over) ON_TWO_OR_ONE(rest)
ON_TWO(shifted_left) ON_TWO(shifted_right)
ON_ONE(negative) ON_ONE(negated) ON_ONE(flipped)
ON_TWO(least) ON_TWO(most) ON_TWO(power) ON_TWO(arc_tangent2)
ON_ONE(size_of) ON_ONE(squares_root) ON_ONE(one_over_root) ON_ONE(exponential) ON_ONE(exponential2) ON_ONE(logarithm)
ON_ONE(logarithm2) ON_ONE(sine) ON_ONE(cosine) ON_ONE(tangent) ON_ONE(tangent_h) ON_ONE(arc_sine) ON_ONE(arc_cosine)
ON_ONE(arc_tangent) ON_ONE(floor_of) ON_ONE(ceiling_of) ON_ONE(whole_part) ON_ONE(nearest) ON_ONE(fraction) ON_ONE(sign_of)
// These take any type already, so what they do to vectors has to be the better match.
#define PARTS(name, R) \
    template <class T> FN vec<R, 2> name(vec<T, 2> a, vec<T, 2> b) { return {name(a.x, b.x), name(a.y, b.y)}; } \
    template <class T> FN vec<R, 3> name(vec<T, 3> a, vec<T, 3> b) { \
        return {name(a.x, b.x), name(a.y, b.y), name(a.z, b.z)}; \
    } \
    template <class T> FN vec<R, 4> name(vec<T, 4> a, vec<T, 4> b) { \
        return {name(a.x, b.x), name(a.y, b.y), name(a.z, b.z), name(a.w, b.w)}; \
    }
PARTS(both, T) PARTS(either, T) PARTS(differing, T)
PARTS(same, bool) PARTS(unlike, bool) PARTS(below, bool) PARTS(upto, bool) PARTS(above, bool) PARTS(from, bool)

template <class T> FN T clamped(T a, T low, T high) { return least(most(a, low), high); }
template <class T> FN T mixed(T a, T b, T t) { return sum(times(a, less(to<f32>(1.f), t)), times(b, t)); }
FN f32 fused(f32 a, f32 b, f32 c) { return MATH(fma)(a, b, c); }

FN u32 packed_bytes(vec<i32, 4> v) { return ((u32)v.x & 255u) | ((u32)v.y & 255u) << 8 | ((u32)v.z & 255u) << 16 | (u32)v.w << 24; }
template <class T> FN T dot(vec<T, 2> a, vec<T, 2> b) { return sum(times(a.x, b.x), times(a.y, b.y)); }
template <class T> FN T dot(vec<T, 3> a, vec<T, 3> b) {
    return sum(sum(times(a.x, b.x), times(a.y, b.y)), times(a.z, b.z));
}
template <class T> FN T dot(vec<T, 4> a, vec<T, 4> b) {
    return sum(sum(sum(times(a.x, b.x), times(a.y, b.y)), times(a.z, b.z)), times(a.w, b.w));
}
FN f32 length(f32 a) { return size_of(a); }
template <int N> FN f32 length(vec<f32, N> a) { return squares_root(dot(a, a)); }
template <class T> FN f32 distance(T a, T b) { return length(less(a, b)); }
template <int N> FN vec<f32, N> normalize(vec<f32, N> a) { return over(a, length(a)); }
template <class T> FN vec<T, 3> cross(vec<T, 3> a, vec<T, 3> b) {
    return {less(times(a.y, b.z), times(b.y, a.z)), less(times(a.z, b.x), times(b.z, a.x)), less(times(a.x, b.y), times(b.x, a.y))};
}
template <int N> FN bool all_of(vec<bool, N> v) { bool r = true; for (int i = 0; i < N; i++) r = r && at(v, i); return r; }
template <int N> FN bool any_of(vec<bool, N> v) { bool r = false; for (int i = 0; i < N; i++) r = r || at(v, i); return r; }
FN bool all_of(bool v) { return v; }
FN bool any_of(bool v) { return v; }
template <class T> FN T chosen(bool c, T a, T b) { return c ? a : b; }
template <class T> FN vec<T, 2> chosen(vec<bool, 2> c, vec<T, 2> a, vec<T, 2> b) { return {c.x ? a.x : b.x, c.y ? a.y : b.y}; }
template <class T> FN vec<T, 3> chosen(vec<bool, 3> c, vec<T, 3> a, vec<T, 3> b) {
    return {c.x ? a.x : b.x, c.y ? a.y : b.y, c.z ? a.z : b.z};
}
template <class T> FN vec<T, 4> chosen(vec<bool, 4> c, vec<T, 4> a, vec<T, 4> b) {
    return {c.x ? a.x : b.x, c.y ? a.y : b.y, c.z ? a.z : b.z, c.w ? a.w : b.w};
}

// ---- Matrices, by columns
template <int C, int R> struct mat { vec<f32, R> column[C]; };
template <int C, int R> FN vec<f32, R>& at(mat<C, R>& m, u32 i) { return m.column[INDEX(i, C)]; }
template <int C, int R> FN const vec<f32, R>& at(const mat<C, R>& m, u32 i) { return m.column[INDEX(i, C)]; }
template <int C, int R> FN vec<f32, R> times(mat<C, R> m, vec<f32, C> v) {
    vec<f32, R> r = times(m.column[0], at(v, 0));
    for (int i = 1; i < C; i++) r = sum(r, times(m.column[i], at(v, i)));
    return r;
}
template <int C, int R> FN vec<f32, C> times(vec<f32, R> v, mat<C, R> m) {
    vec<f32, C> r;
    for (int i = 0; i < C; i++) at(r, i) = dot(v, m.column[i]);
    return r;
}
template <int C, int K, int R> FN mat<C, R> times(mat<K, R> a, mat<C, K> b) {
    mat<C, R> r;
    for (int i = 0; i < C; i++) r.column[i] = times(a, b.column[i]);
    return r;
}
template <int C, int R> FN mat<C, R> times(mat<C, R> m, f32 s) {
    for (int i = 0; i < C; i++) m.column[i] = times(m.column[i], s);
    return m;
}
template <int C, int R> FN mat<C, R> times(f32 s, mat<C, R> m) { return times(m, s); }
template <int C, int R> FN mat<C, R> sum(mat<C, R> a, mat<C, R> b) {
    for (int i = 0; i < C; i++) a.column[i] = sum(a.column[i], b.column[i]);
    return a;
}
template <int C, int R> FN mat<C, R> less(mat<C, R> a, mat<C, R> b) {
    for (int i = 0; i < C; i++) a.column[i] = less(a.column[i], b.column[i]);
    return a;
}
template <int C, int R> FN mat<R, C> transposed(mat<C, R> m) {
    mat<R, C> r;
    for (int i = 0; i < C; i++) for (int j = 0; j < R; j++) at(r.column[j], i) = at(m.column[i], j);
    return r;
}
FN f32 determinant(mat<2, 2> m) { return m.column[0].x * m.column[1].y - m.column[1].x * m.column[0].y; }
FN f32 determinant(mat<3, 3> m) { return dot(m.column[0], cross(m.column[1], m.column[2])); }

// ---- The matrices that a subgroup multiplies together. Here every invocation works all of each by itself, which gives
// the same numbers and none of the speed.
template <class T, int C, int R> struct together { T number[C][R]; };
template <class T> FN T* numbers_at(T* p) { return p; }
template <class T, int N> FN T* numbers_at(vec<T, N>* p) { return &p->x; }
template <int C, int R, bool ROWS, class T> FN together<T, C, R> taken_together(const T* p, u32 step) {
    together<T, C, R> m;
    for (int c = 0; c < C; c++) for (int r = 0; r < R; r++) m.number[c][r] = ROWS ? p[r * step + c] : p[c * step + r];
    return m;
}
template <int C, int R, bool ROWS, class P> FN auto load_together(P* place, u32 stride) {
    return taken_together<C, R, ROWS>(numbers_at(place), stride * (u32)(sizeof(P) / sizeof(*numbers_at(place))));
}
template <bool ROWS, class T, int C, int R, class P> FN void store_together(const together<T, C, R>& m, P* place, u32 stride) {
    T* p = numbers_at(place);
    const u32 step = stride * (u32)(sizeof(P) / sizeof(T));
    for (int c = 0; c < C; c++) for (int r = 0; r < R; r++) p[ROWS ? r * step + c : c * step + r] = m.number[c][r];
}
template <class A, class B, class T, int C, int K, int R>
FN together<T, C, R> multiply_together(const together<A, K, R>& a, const together<B, C, K>& b, const together<T, C, R>& add) {
    together<T, C, R> m;
    for (int c = 0; c < C; c++) for (int r = 0; r < R; r++) {
        f32 s = (f32)add.number[c][r];
        for (int k = 0; k < K; k++) s += (f32)a.number[k][r] * (f32)b.number[c][k];
        m.number[c][r] = to<T>(s);
    }
    return m;
}

// ---- Arrays, whose elements lie S bytes apart
template <class T, int S, bool P = (S > (int)sizeof(T))> struct Element { T v; char padding[S - sizeof(T)]; };
template <class T, int S> struct Element<T, S, false> { T v; };
template <class T, u32 N, int S = sizeof(T)> struct arr {
    static_assert(sizeof(Element<T, S>) == S, "elements lie as WGSL has them");
    Element<T, S> element[N];
};
template <class T, u32 N, int S> FN T& at(arr<T, N, S>& a, u32 i) { return a.element[INDEX(i, N)].v; }
template <class T, u32 N, int S> FN const T& at(const arr<T, N, S>& a, u32 i) { return a.element[INDEX(i, N)].v; }
// An array that is as long as its buffer.
template <class T, int S = sizeof(T)> struct run {
    static_assert(sizeof(Element<T, S>) == S, "elements lie as WGSL has them");
    Element<T, S>* element;
    u32 count;
};
template <class T, int S> FN T& at(const run<T, S>& a, u32 i) { return a.element[INDEX(i, a.count)].v; }

// ---- Atomics
template <class T> struct Swapped { T old; bool done; };
#ifdef __CUDACC__
template <class T> FN T atomic_add(T& a, T v) { return atomicAdd(&a, v); }
template <class T> FN T atomic_less(T& a, T v) { return atomicSub(&a, v); }
template <class T> FN T atomic_least(T& a, T v) { return atomicMin(&a, v); }
template <class T> FN T atomic_most(T& a, T v) { return atomicMax(&a, v); }
template <class T> FN T atomic_and(T& a, T v) { return atomicAnd(&a, v); }
template <class T> FN T atomic_or(T& a, T v) { return atomicOr(&a, v); }
template <class T> FN T atomic_xor(T& a, T v) { return atomicXor(&a, v); }
template <class T> FN T atomic_swap(T& a, T v) { return atomicExch(&a, v); }
template <class T> FN Swapped<T> atomic_swap_if(T& a, T was, T v) { T old = atomicCAS(&a, was, v); return {old, old == was}; }
template <class T> FN T atomic_get(const T& a) { return *(const volatile T*)&a; }
template <class T> FN void atomic_set(T& a, T v) { *(volatile T*)&a = v; }
#else
template <class T> FN T atomic_add(T& a, T v) { return __atomic_fetch_add(&a, v, __ATOMIC_RELAXED); }
template <class T> FN T atomic_less(T& a, T v) { return __atomic_fetch_sub(&a, v, __ATOMIC_RELAXED); }
template <class T> FN T atomic_and(T& a, T v) { return __atomic_fetch_and(&a, v, __ATOMIC_RELAXED); }
template <class T> FN T atomic_or(T& a, T v) { return __atomic_fetch_or(&a, v, __ATOMIC_RELAXED); }
template <class T> FN T atomic_xor(T& a, T v) { return __atomic_fetch_xor(&a, v, __ATOMIC_RELAXED); }
template <class T> FN T atomic_swap(T& a, T v) { return __atomic_exchange_n(&a, v, __ATOMIC_RELAXED); }
template <class T> FN Swapped<T> atomic_swap_if(T& a, T was, T v) {
    bool done = __atomic_compare_exchange_n(&a, &was, v, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    return {was, done};
}
template <class T> FN T atomic_get(const T& a) { return __atomic_load_n(&a, __ATOMIC_RELAXED); }
template <class T> FN void atomic_set(T& a, T v) { __atomic_store_n(&a, v, __ATOMIC_RELAXED); }
FN f32 atomic_swap(f32& a, f32 v) {
    f32 old;
    __atomic_exchange(&a, &v, &old, __ATOMIC_RELAXED);
    return old;
}
FN f32 atomic_add(f32& a, f32 v) {
    f32 old, sum;
    __atomic_load(&a, &old, __ATOMIC_RELAXED);
    do sum = old + v;
    while (!__atomic_compare_exchange(&a, &old, &sum, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
    return old;
}
template <class T> FN T atomic_least(T& a, T v) {
    T old = atomic_get(a);
    while (v < old && !__atomic_compare_exchange_n(&a, &old, v, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    return old;
}
template <class T> FN T atomic_most(T& a, T v) {
    T old = atomic_get(a);
    while (v > old && !__atomic_compare_exchange_n(&a, &old, v, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    return old;
}
#endif

// ---- Where an invocation is, and how the invocations of a workgroup wait for each other
struct Place { vec<u32, 3> group, groups, inside; };
// The invocations of a warp run in step: they are what WGSL calls a subgroup.
#define TEAM 32u
#ifdef __CUDACC__
FN void wait_for_all() { __syncthreads(); }
FN u32 in_team() { return threadIdx.x % TEAM; }
#else
// Each invocation of a workgroup has a stack of its own. One that waits hands over to the next.
extern "C" void nedo_switch(void** save, void* load);
__asm__(R"(
.text
.local nedo_switch
.type nedo_switch,@function
nedo_switch:
    pushq %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq %rsp, (%rdi)
    movq %rsi, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    popq %rbp
    ret
.size nedo_switch,.-nedo_switch
)");
// What an invocation is about: running, waiting for its warp or for the whole workgroup, or done.
enum Doing : u32 { RUNNING, WAITS_FOR_TEAM, WAITS_FOR_ALL, OVER, DOINGS };
struct Fibers {
    static constexpr size_t STACK = 256 * 1024;
    void* main;
    void* at[256];
    Doing doing[256];
    u32 current;
    char* stacks = nullptr;
    void (*body)(u32);
    ~Fibers() { std::free(stacks); }

    // Lets invocations from [first] on run for as long as they can, and gives what they all wait for then, or DOINGS
    // where that differs.
    Doing run_from(u32 first, u32 count) {
        for (u32 i = first; i < first + count; i++) {
            if (doing[i] != RUNNING) continue;
            current = i;
            nedo_switch(&main, at[i]);
        }
        for (u32 i = first + 1; i < first + count; i++) if (doing[i] != doing[first]) return DOINGS;
        return doing[first];
    }
    void go_on(u32 first, u32 count) { for (u32 i = first; i < first + count; i++) doing[i] = RUNNING; }
};
static thread_local Fibers fibers;
static void fiber_begins() {
    Fibers& f = fibers;
    f.body(f.current);
    f.doing[f.current] = OVER;
    void* unused;
    nedo_switch(&unused, f.main);
}
inline void wait_for(Doing whom) {
    fibers.doing[fibers.current] = whom;
    nedo_switch(&fibers.at[fibers.current], fibers.main);
}
inline void wait_for_all() { wait_for(WAITS_FOR_ALL); }
inline void wait_for_team() { wait_for(WAITS_FOR_TEAM); }
inline u32 in_team() { return fibers.current % TEAM; }
static void run_together(u32 count, void (*body)(u32)) {
    Fibers& f = fibers;
    if (!f.stacks) f.stacks = (char*)std::aligned_alloc(64, Fibers::STACK * count);
    f.body = body;
    for (u32 i = 0; i < count; i++) {
        void** top = (void**)(f.stacks + Fibers::STACK * (i + 1) - 64);
        top[0] = (void*)fiber_begins;
        f.at[i] = top - 6;
        f.doing[i] = RUNNING;
    }
    // Whole warps wait at the same barrier, and all of them do or all of them are done.
    for (;;) {
        Doing all = DOINGS;
        for (u32 first = 0; first < count; first += TEAM) {
            u32 size = count - first < TEAM ? count - first : TEAM;
            Doing team;
            while ((team = f.run_from(first, size)) == WAITS_FOR_TEAM) f.go_on(first, size);
            if (team == DOINGS || (first > 0 && team != all)) {
                std::fprintf(stderr, "%s: invocations wait for others that do not come\n", running);
                std::abort();
            }
            all = team;
        }
        if (all == OVER) return;
        f.go_on(0, count);
    }
}
#endif

// ---- What the invocations of a warp tell each other at once
#ifdef __CUDACC__
template <class T> FN T of_lane(T x, u32 lane) { return __shfl_sync(0xffffffffu, x, lane); }
FN vec<u32, 4> voted(bool vote) { return {__ballot_sync(0xffffffffu, vote), 0u, 0u, 0u}; }
FN u32 summed_upto(u32 x) {
    for (u32 apart = 1u; apart < TEAM; apart <<= 1) {
        u32 before = __shfl_up_sync(0xffffffffu, x, apart);
        if (in_team() >= apart) x += before;
    }
    return x;
}
#else
// Each shows the others a number and waits before it reads theirs, and again before anyone shows a new one.
static thread_local u32 shown[256];
template <class F> auto among_team(u32 mine, F f) -> decltype(f(shown)) {
    shown[fibers.current] = mine;
    wait_for_team();
    auto r = f(shown + fibers.current - in_team());
    wait_for_team();
    return r;
}
template <class T> T of_lane(T x, u32 lane) {
    return bits<T>(among_team(bits<u32>(x), [=](const u32* all) { return all[INDEX(lane, TEAM)]; }));
}
inline vec<u32, 4> voted(bool vote) {
    return {among_team(vote, [](const u32* all) { u32 r = 0; for (u32 i = 0; i < TEAM; i++) r |= all[i] << i; return r; }), 0u, 0u, 0u};
}
inline u32 summed_upto(u32 x) {
    return among_team(x, [](const u32* all) { u32 r = 0; for (u32 i = 0; i <= in_team(); i++) r += all[i]; return r; });
}
#endif
