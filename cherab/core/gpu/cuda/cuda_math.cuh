#pragma once

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define CUDA_HD __host__ __device__
#define CUDA_D  __device__
#define CUDA_FORCEINLINE __forceinline__
#else
#define CUDA_HD
#define CUDA_D
#define CUDA_FORCEINLINE inline

// Host-only vector struct fallbacks so cuda_math.cuh & cuda_bvh.cuh can be
// compiled and unit-tested natively with clang++/g++ (e.g. on macOS without nvcc).
struct alignas(8) float2 { float x, y; };
struct float3 { float x, y, z; };
struct alignas(16) float4 { float x, y, z, w; };
struct int3 { int32_t x, y, z; };
struct alignas(8) uint2 { uint32_t x, y; };
struct uint3 { uint32_t x, y, z; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
#endif

static_assert(sizeof(float2) == 8,  "float2 must be 8 bytes");
static_assert(sizeof(float3) == 12, "float3 must be 12 bytes (packed)");
static_assert(sizeof(float4) == 16, "float4 must be 16 bytes");
static_assert(sizeof(int3)   == 12, "int3 must be 12 bytes (packed)");
static_assert(sizeof(uint2)  == 8,  "uint2 must be 8 bytes");
static_assert(sizeof(uint3)  == 12, "uint3 must be 12 bytes (packed)");
static_assert(sizeof(uint4)  == 16, "uint4 must be 16 bytes");

namespace cherab_cuda {

// ============================================================================
// Constants (exact match to Metal shaders)
// ============================================================================
constexpr float PI_F             = 3.14159265358979323846f;
constexpr float INV_PI_F         = 0.31830988618379067154f;
constexpr float INV_SQRT2_F      = 0.70710678118654752440f;
constexpr float INV_SQRT2PI_F    = 0.39894228040143267794f;
constexpr float INV_SPEED_LIGHT  = 1.0f / 299792458.0f;
constexpr float ZEEMAN_COEFF     = 5.78838180123e-5f / 1239.8419738620933f;
constexpr float GAUSS_CUTOFF     = 5.5f;
constexpr float STARK_CUTOFF     = 50.0f;
constexpr float STARK_NORM_COEFF = 2.641279471021934f;
constexpr float BES_STARK_FACTOR = 2.77e-8f;

constexpr uint32_t MAT_ABSORBING       = 0u;
constexpr uint32_t MAT_ROUGH_CONDUCTOR = 1u;
constexpr uint32_t MAT_CONDUCTOR       = 2u;
constexpr uint32_t MAT_LAMBERT         = 3u;
constexpr uint32_t MAT_DIELECTRIC          = 4u;
constexpr uint32_t MAT_UNIFORM_EMITTER     = 5u;
constexpr uint32_t MAT_POLARISED_MIXTURE           = 6u;
constexpr uint32_t MAT_THIN_FILM_CONDUCTOR         = 7u;
constexpr uint32_t MAT_ANISOTROPIC_ROUGH_CONDUCTOR = 8u;
constexpr uint32_t MAT_MEASURED_MUELLER_BRDF       = 9u;

constexpr uint32_t OBS_PINHOLE    = 0u;
constexpr uint32_t OBS_FIBREOPTIC = 1u;
constexpr uint32_t OBS_SIGHTLINE  = 2u;

constexpr uint32_t MAX_CHANNELS = 16u;

constexpr uint32_t LINESHAPE_GAUSSIAN     = 0u;
constexpr uint32_t LINESHAPE_ZEEMAN       = 1u;
constexpr uint32_t LINESHAPE_PARAM_ZEEMAN = 2u;
constexpr uint32_t LINESHAPE_STARK        = 3u;
constexpr uint32_t LINESHAPE_BES_MSE      = 4u;

constexpr uint32_t BEAM_FLAG_ANALYTIC_GAUSS = 1u;
constexpr uint32_t BEAM_FLAG_CLAMP_ZERO     = 2u;
constexpr uint32_t BEAM_FLAG_HAS_BFIELD     = 4u;

constexpr uint32_t ZEEMAN_PI    = 0u;
constexpr uint32_t ZEEMAN_SIGMA = 1u;
constexpr uint32_t ZEEMAN_NO    = 2u;

constexpr uint32_t CONT_KNOTS           = 32u;
constexpr uint32_t SHARED_SPEC_MAX_BINS = 4096u;

constexpr uint8_t TRI_FLAG_HAS_LINE       = 1u;
constexpr uint8_t TRI_FLAG_HAS_AXISYM_VEL = 2u;
constexpr uint8_t TRI_FLAG_HAS_NONZERO_B  = 4u;
constexpr uint8_t TRI_FLAG_HAS_CONT       = 8u;

// ============================================================================
// Vector constructors & arithmetic
// ============================================================================
CUDA_HD CUDA_FORCEINLINE float2 make_f2(float x, float y) { float2 v{x, y}; return v; }
CUDA_HD CUDA_FORCEINLINE float2 make_f2(float s) { float2 v{s, s}; return v; }
CUDA_HD CUDA_FORCEINLINE float3 make_f3(float x, float y, float z) { float3 v{x, y, z}; return v; }
CUDA_HD CUDA_FORCEINLINE float3 make_f3(float s) { float3 v{s, s, s}; return v; }
CUDA_HD CUDA_FORCEINLINE float4 make_f4(float x, float y, float z, float w) { float4 v{x, y, z, w}; return v; }
CUDA_HD CUDA_FORCEINLINE float4 make_f4(float s) { float4 v{s, s, s, s}; return v; }
CUDA_HD CUDA_FORCEINLINE uint2  make_u2(uint32_t x, uint32_t y) { uint2 v{x, y}; return v; }
CUDA_HD CUDA_FORCEINLINE uint4  make_u4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { uint4 v{x, y, z, w}; return v; }
CUDA_HD CUDA_FORCEINLINE float3 f4_xyz(const float4 &a) { return make_f3(a.x, a.y, a.z); }
CUDA_HD CUDA_FORCEINLINE float2 f4_xy(const float4 &a) { return make_f2(a.x, a.y); }
CUDA_HD CUDA_FORCEINLINE float2 f4_zw(const float4 &a) { return make_f2(a.z, a.w); }

// float2 ops
CUDA_HD CUDA_FORCEINLINE float2 operator+(float2 a, float2 b) { return make_f2(a.x + b.x, a.y + b.y); }
CUDA_HD CUDA_FORCEINLINE float2 operator-(float2 a, float2 b) { return make_f2(a.x - b.x, a.y - b.y); }
CUDA_HD CUDA_FORCEINLINE float2 operator-(float2 a) { return make_f2(-a.x, -a.y); }
CUDA_HD CUDA_FORCEINLINE float2 operator*(float2 a, float s) { return make_f2(a.x * s, a.y * s); }
CUDA_HD CUDA_FORCEINLINE float2 operator*(float s, float2 a) { return make_f2(a.x * s, a.y * s); }
CUDA_HD CUDA_FORCEINLINE float2 &operator*=(float2 &a, float s) { a.x *= s; a.y *= s; return a; }

// float3 ops
CUDA_HD CUDA_FORCEINLINE float3 operator+(float3 a, float3 b) { return make_f3(a.x + b.x, a.y + b.y, a.z + b.z); }
CUDA_HD CUDA_FORCEINLINE float3 operator-(float3 a, float3 b) { return make_f3(a.x - b.x, a.y - b.y, a.z - b.z); }
CUDA_HD CUDA_FORCEINLINE float3 operator-(float3 a) { return make_f3(-a.x, -a.y, -a.z); }
CUDA_HD CUDA_FORCEINLINE float3 operator*(float3 a, float3 b) { return make_f3(a.x * b.x, a.y * b.y, a.z * b.z); }
CUDA_HD CUDA_FORCEINLINE float3 operator*(float3 a, float s) { return make_f3(a.x * s, a.y * s, a.z * s); }
CUDA_HD CUDA_FORCEINLINE float3 operator*(float s, float3 a) { return make_f3(a.x * s, a.y * s, a.z * s); }
CUDA_HD CUDA_FORCEINLINE float3 operator/(float3 a, float s) { float inv = 1.0f / s; return make_f3(a.x * inv, a.y * inv, a.z * inv); }
CUDA_HD CUDA_FORCEINLINE float3 &operator+=(float3 &a, float3 b) { a.x += b.x; a.y += b.y; a.z += b.z; return a; }
CUDA_HD CUDA_FORCEINLINE float3 &operator*=(float3 &a, float s) { a.x *= s; a.y *= s; a.z *= s; return a; }

// float4 ops
CUDA_HD CUDA_FORCEINLINE float4 operator+(float4 a, float4 b) { return make_f4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
CUDA_HD CUDA_FORCEINLINE float4 operator-(float4 a, float4 b) { return make_f4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
CUDA_HD CUDA_FORCEINLINE float4 operator*(float4 a, float4 b) { return make_f4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
CUDA_HD CUDA_FORCEINLINE float4 operator*(float4 a, float s) { return make_f4(a.x * s, a.y * s, a.z * s, a.w * s); }
CUDA_HD CUDA_FORCEINLINE float4 operator*(float s, float4 a) { return make_f4(a.x * s, a.y * s, a.z * s, a.w * s); }
CUDA_HD CUDA_FORCEINLINE float4 &operator*=(float4 &a, float s) { a.x *= s; a.y *= s; a.z *= s; a.w *= s; return a; }
CUDA_HD CUDA_FORCEINLINE float4 &operator*=(float4 &a, float4 b) { a.x *= b.x; a.y *= b.y; a.z *= b.z; a.w *= b.w; return a; }

// Scalar & vector math helpers
CUDA_HD CUDA_FORCEINLINE float fmin_f(float a, float b) { return a < b ? a : b; }
CUDA_HD CUDA_FORCEINLINE float fmax_f(float a, float b) { return a > b ? a : b; }
CUDA_HD CUDA_FORCEINLINE int   imin_i(int a, int b) { return a < b ? a : b; }
CUDA_HD CUDA_FORCEINLINE int   imax_i(int a, int b) { return a > b ? a : b; }
CUDA_HD CUDA_FORCEINLINE uint32_t umin_u(uint32_t a, uint32_t b) { return a < b ? a : b; }
CUDA_HD CUDA_FORCEINLINE uint32_t umax_u(uint32_t a, uint32_t b) { return a > b ? a : b; }
CUDA_HD CUDA_FORCEINLINE float clamp_f(float x, float lo, float hi) { return fmin_f(fmax_f(x, lo), hi); }
CUDA_HD CUDA_FORCEINLINE int   clamp_i(int x, int lo, int hi) { return imin_i(imax_i(x, lo), hi); }
CUDA_HD CUDA_FORCEINLINE uint32_t clamp_u(uint32_t x, uint32_t lo, uint32_t hi) { return umin_u(umax_u(x, lo), hi); }
CUDA_HD CUDA_FORCEINLINE float mix_f(float a, float b, float t) { return a + (b - a) * t; }
CUDA_HD CUDA_FORCEINLINE float4 mix_f4(float4 a, float4 b, float t) {
    return make_f4(mix_f(a.x, b.x, t), mix_f(a.y, b.y, t), mix_f(a.z, b.z, t), mix_f(a.w, b.w, t));
}

CUDA_HD CUDA_FORCEINLINE float rsqrt_f(float x) {
#ifdef __CUDA_ARCH__
    return rsqrtf(x);
#else
    return 1.0f / std::sqrt(x);
#endif
}

CUDA_HD CUDA_FORCEINLINE float dot2(float2 a, float2 b) { return a.x * b.x + a.y * b.y; }
CUDA_HD CUDA_FORCEINLINE float dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
CUDA_HD CUDA_FORCEINLINE float3 cross3(float3 a, float3 b) {
    return make_f3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}
CUDA_HD CUDA_FORCEINLINE float length3(float3 a) { return sqrtf(dot3(a, a)); }
CUDA_HD CUDA_FORCEINLINE float3 normalize3(float3 a) {
    float l2 = dot3(a, a);
    if (l2 <= 0.0f) return make_f3(0.0f, 0.0f, 0.0f);
    return a * rsqrt_f(l2);
}

CUDA_HD CUDA_FORCEINLINE uint32_t reverse_bits32(uint32_t x) {
#ifdef __CUDA_ARCH__
    return __brev(x);
#else
    x = ((x & 0x55555555u) << 1u) | ((x >> 1u) & 0x55555555u);
    x = ((x & 0x33333333u) << 2u) | ((x >> 2u) & 0x33333333u);
    x = ((x & 0x0F0F0F0Fu) << 4u) | ((x >> 4u) & 0x0F0F0F0Fu);
    x = ((x & 0x00FF00FFu) << 8u) | ((x >> 8u) & 0x00FF00FFu);
    return (x << 16u) | (x >> 16u);
#endif
}

CUDA_HD CUDA_FORCEINLINE uint32_t mulhi32(uint32_t a, uint32_t b) {
#ifdef __CUDA_ARCH__
    return __umulhi(a, b);
#else
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32u);
#endif
}

// ============================================================================
// Warp-cooperative helpers (CUDA 32-thread warp == Metal 32-lane SIMD-group)
// ============================================================================
#ifdef __CUDACC__
CUDA_D CUDA_FORCEINLINE float warp_shfl(float val, int src_lane) {
    return __shfl_sync(0xFFFFFFFFu, val, src_lane);
}
CUDA_D CUDA_FORCEINLINE uint32_t warp_broadcast0_u(uint32_t val) {
    return __shfl_sync(0xFFFFFFFFu, val, 0);
}
CUDA_D CUDA_FORCEINLINE float warp_broadcast0_f(float val) {
    return __shfl_sync(0xFFFFFFFFu, val, 0);
}
CUDA_D CUDA_FORCEINLINE float warp_shfl_down(float val, unsigned int delta) {
    return __shfl_down_sync(0xFFFFFFFFu, val, delta);
}
CUDA_D CUDA_FORCEINLINE float warp_sum(float val) {
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 16);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 8);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 4);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 2);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 1);
    return val;
}
#endif

// ============================================================================
// PCG32 RNG & Exact Burley (2020) / Laine-Karras (2011) Owen-scrambled Sobol QMC
// ============================================================================
CUDA_HD CUDA_FORCEINLINE uint32_t pcg_next(uint32_t &state) {
    state = state * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

CUDA_HD CUDA_FORCEINLINE float rand_uniform(uint32_t &state) {
    return float(pcg_next(state) >> 8u) * (1.0f / 16777216.0f);
}

#ifdef __CUDACC__
static __constant__ uint32_t kSobolV1_dev[32] = {
    0x80000000u, 0xc0000000u, 0xa0000000u, 0xf0000000u, 0x88000000u, 0xcc000000u, 0xaa000000u, 0xff000000u,
    0x80800000u, 0xc0c00000u, 0xa0a00000u, 0xf0f00000u, 0x88880000u, 0xcccc0000u, 0xaaaa0000u, 0xffff0000u,
    0x80008000u, 0xc000c000u, 0xa000a000u, 0xf000f000u, 0x88008800u, 0xcc00cc00u, 0xaa00aa00u, 0xff00ff00u,
    0x80808080u, 0xc0c0c0c0u, 0xa0a0a0a0u, 0xf0f0f0f0u, 0x88888888u, 0xccccccccu, 0xaaaaaaaau, 0xffffffffu
};
static __constant__ uint32_t kSobolV2_dev[32] = {
    0x80000000u, 0xc0000000u, 0x60000000u, 0x90000000u, 0xe8000000u, 0x5c000000u, 0x8e000000u, 0xc5000000u,
    0x68800000u, 0x9cc00000u, 0xee600000u, 0x55900000u, 0x80680000u, 0xc09c0000u, 0x60ee0000u, 0x90550000u,
    0xe8808000u, 0x5cc0c000u, 0x8e606000u, 0xc5909000u, 0x6868e800u, 0x9c9c5c00u, 0xeeee8e00u, 0x5555c500u,
    0x8000e880u, 0xc0005cc0u, 0x60008e60u, 0x9000c590u, 0xe8006868u, 0x5c009c9cu, 0x8e00eeeeu, 0xc5005555u
};
static __constant__ uint32_t kSobolV3_dev[32] = {
    0x80000000u, 0xc0000000u, 0x20000000u, 0x50000000u, 0xf8000000u, 0x74000000u, 0xa2000000u, 0x93000000u,
    0xd8800000u, 0x25400000u, 0x59e00000u, 0xe6d00000u, 0x78080000u, 0xb40c0000u, 0x82020000u, 0xc3050000u,
    0x208f8000u, 0x51474000u, 0xfbea2000u, 0x75d93000u, 0xa0858800u, 0x914e5400u, 0xdbe79e00u, 0x25db6d00u,
    0x58800080u, 0xe54000c0u, 0x79e00020u, 0xb6d00050u, 0x800800f8u, 0xc00c0074u, 0x200200a2u, 0x50050093u
};
static __constant__ uint32_t kSobolV4_dev[32] = {
    0x80000000u, 0x40000000u, 0x20000000u, 0xb0000000u, 0xf8000000u, 0xdc000000u, 0x7a000000u, 0x9d000000u,
    0x5a800000u, 0x2fc00000u, 0xa1600000u, 0xf0b00000u, 0xda880000u, 0x6fc40000u, 0x81620000u, 0x40bb0000u,
    0x22878000u, 0xb3c9c000u, 0xfb65a000u, 0xddb2d000u, 0x78022800u, 0x9c0b3c00u, 0x5a0fb600u, 0x2d0ddb00u,
    0xa2878080u, 0xf3c9c040u, 0xdb65a020u, 0x6db2d0b0u, 0x800228f8u, 0x400b3cdcu, 0x200fb67au, 0xb00ddb9du
};
#endif

static constexpr uint32_t kSobolV1_host[32] = {
    0x80000000u, 0xc0000000u, 0xa0000000u, 0xf0000000u, 0x88000000u, 0xcc000000u, 0xaa000000u, 0xff000000u,
    0x80800000u, 0xc0c00000u, 0xa0a00000u, 0xf0f00000u, 0x88880000u, 0xcccc0000u, 0xaaaa0000u, 0xffff0000u,
    0x80008000u, 0xc000c000u, 0xa000a000u, 0xf000f000u, 0x88008800u, 0xcc00cc00u, 0xaa00aa00u, 0xff00ff00u,
    0x80808080u, 0xc0c0c0c0u, 0xa0a0a0a0u, 0xf0f0f0f0u, 0x88888888u, 0xccccccccu, 0xaaaaaaaau, 0xffffffffu
};
static constexpr uint32_t kSobolV2_host[32] = {
    0x80000000u, 0xc0000000u, 0x60000000u, 0x90000000u, 0xe8000000u, 0x5c000000u, 0x8e000000u, 0xc5000000u,
    0x68800000u, 0x9cc00000u, 0xee600000u, 0x55900000u, 0x80680000u, 0xc09c0000u, 0x60ee0000u, 0x90550000u,
    0xe8808000u, 0x5cc0c000u, 0x8e606000u, 0xc5909000u, 0x6868e800u, 0x9c9c5c00u, 0xeeee8e00u, 0x5555c500u,
    0x8000e880u, 0xc0005cc0u, 0x60008e60u, 0x9000c590u, 0xe8006868u, 0x5c009c9cu, 0x8e00eeeeu, 0xc5005555u
};
static constexpr uint32_t kSobolV3_host[32] = {
    0x80000000u, 0xc0000000u, 0x20000000u, 0x50000000u, 0xf8000000u, 0x74000000u, 0xa2000000u, 0x93000000u,
    0xd8800000u, 0x25400000u, 0x59e00000u, 0xe6d00000u, 0x78080000u, 0xb40c0000u, 0x82020000u, 0xc3050000u,
    0x208f8000u, 0x51474000u, 0xfbea2000u, 0x75d93000u, 0xa0858800u, 0x914e5400u, 0xdbe79e00u, 0x25db6d00u,
    0x58800080u, 0xe54000c0u, 0x79e00020u, 0xb6d00050u, 0x800800f8u, 0xc00c0074u, 0x200200a2u, 0x50050093u
};
static constexpr uint32_t kSobolV4_host[32] = {
    0x80000000u, 0x40000000u, 0x20000000u, 0xb0000000u, 0xf8000000u, 0xdc000000u, 0x7a000000u, 0x9d000000u,
    0x5a800000u, 0x2fc00000u, 0xa1600000u, 0xf0b00000u, 0xda880000u, 0x6fc40000u, 0x81620000u, 0x40bb0000u,
    0x22878000u, 0xb3c9c000u, 0xfb65a000u, 0xddb2d000u, 0x78022800u, 0x9c0b3c00u, 0x5a0fb600u, 0x2d0ddb00u,
    0xa2878080u, 0xf3c9c040u, 0xdb65a020u, 0x6db2d0b0u, 0x800228f8u, 0x400b3cdcu, 0x200fb67au, 0xb00ddb9du
};

CUDA_HD CUDA_FORCEINLINE uint32_t laine_karras_perm(uint32_t x, uint32_t seed) {
    x += seed;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return x;
}

CUDA_HD CUDA_FORCEINLINE uint32_t owen_scramble(uint32_t x, uint32_t seed) {
    return reverse_bits32(laine_karras_perm(reverse_bits32(x), seed));
}

CUDA_HD CUDA_FORCEINLINE float2 sobol2_owen(uint32_t idx, uint32_t seed) {
    uint32_t x0 = reverse_bits32(idx);
    uint32_t x1 = 0u;
    uint32_t tmp = idx;
    for (uint32_t b = 0u; tmp != 0u; ++b, tmp >>= 1u) {
        if (tmp & 1u) {
#ifdef __CUDA_ARCH__
            x1 ^= kSobolV1_dev[b];
#else
            x1 ^= kSobolV1_host[b];
#endif
        }
    }
    constexpr float inv32 = 1.0f / 4294967296.0f;
    return make_f2(
        float(owen_scramble(x0, seed ^ 0x1b873593u)) * inv32,
        float(owen_scramble(x1, seed ^ 0x85ebca6bu)) * inv32
    );
}

CUDA_HD CUDA_FORCEINLINE float4 sobol4_owen(uint32_t idx, uint32_t seed) {
    uint32_t x0 = reverse_bits32(idx);
    uint32_t x1 = 0u, x2 = 0u, x3 = 0u;
    uint32_t tmp = idx;
    for (uint32_t b = 0u; tmp != 0u; ++b, tmp >>= 1u) {
        if (tmp & 1u) {
#ifdef __CUDA_ARCH__
            x1 ^= kSobolV1_dev[b];
            x2 ^= kSobolV2_dev[b];
            x3 ^= kSobolV3_dev[b];
#else
            x1 ^= kSobolV1_host[b];
            x2 ^= kSobolV2_host[b];
            x3 ^= kSobolV3_host[b];
#endif
        }
    }
    constexpr float inv32 = 1.0f / 4294967296.0f;
    return make_f4(
        float(owen_scramble(x0, seed ^ 0x1b873593u)) * inv32,
        float(owen_scramble(x1, seed ^ 0x85ebca6bu)) * inv32,
        float(owen_scramble(x2, seed ^ 0xc2b2ae35u)) * inv32,
        float(owen_scramble(x3, seed ^ 0x27d4eb2fu)) * inv32
    );
}

CUDA_HD CUDA_FORCEINLINE float4 sobol5_owen_hero(uint32_t idx, uint32_t seed, uint32_t &u_wl_out) {
    uint32_t x0 = reverse_bits32(idx);
    uint32_t x1 = 0u, x2 = 0u, x3 = 0u, x4 = 0u;
    uint32_t tmp = idx;
    for (uint32_t b = 0u; tmp != 0u; ++b, tmp >>= 1u) {
        if (tmp & 1u) {
#ifdef __CUDA_ARCH__
            x1 ^= kSobolV1_dev[b];
            x2 ^= kSobolV2_dev[b];
            x3 ^= kSobolV3_dev[b];
            x4 ^= kSobolV4_dev[b];
#else
            x1 ^= kSobolV1_host[b];
            x2 ^= kSobolV2_host[b];
            x3 ^= kSobolV3_host[b];
            x4 ^= kSobolV4_host[b];
#endif
        }
    }
    u_wl_out = owen_scramble(x4, seed ^ 0x517cc1b7u);
    constexpr float inv32 = 1.0f / 4294967296.0f;
    return make_f4(
        float(owen_scramble(x0, seed ^ 0x1b873593u)) * inv32,
        float(owen_scramble(x1, seed ^ 0x85ebca6bu)) * inv32,
        float(owen_scramble(x2, seed ^ 0xc2b2ae35u)) * inv32,
        float(owen_scramble(x3, seed ^ 0x27d4eb2fu)) * inv32
    );
}

// ============================================================================
// Physics & Geometry Helpers (shared across plasma, spectral, optical kernels)
// ============================================================================
CUDA_HD CUDA_FORCEINLINE float fast_erfc_pos(float ax) {
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    return poly * expf(-ax * ax);
}

CUDA_HD CUDA_FORCEINLINE float fresnel_conductor(float ci, float n, float k) {
    float ci2 = ci * ci;
    float k0 = n * n + k * k;
    float k1 = k0 * ci2 + 1.0f;
    float k2 = 2.0f * n * ci;
    float k3 = k0 + ci2;
    return 0.5f * ((k1 - k2) / (k1 + k2) + (k3 - k2) / (k3 + k2));
}

CUDA_HD CUDA_FORCEINLINE float smith_g1_ggx(float vz, float r2) {
    return 2.0f * vz / (vz + sqrtf(r2 + (1.0f - r2) * (vz * vz)));
}

CUDA_HD CUDA_FORCEINLINE float ggx_d(float hz, float r2) {
    float hz2 = hz * hz;
    float d = hz2 * (r2 - 1.0f) + 1.0f;
    return r2 / fmax_f(1e-12f, PI_F * d * d);
}

CUDA_HD CUDA_FORCEINLINE void build_orthonormal_basis(float3 n, float3 &t, float3 &b) {
    float3 up = (fabsf(n.z) < 0.999f) ? make_f3(0.0f, 0.0f, 1.0f) : make_f3(1.0f, 0.0f, 0.0f);
    t = normalize3(cross3(up, n));
    b = cross3(n, t);
}

CUDA_HD CUDA_FORCEINLINE void barycentric_2d(
    float2 v0, float2 v1, float2 v2,
    float px, float py,
    float &alpha, float &beta, float &gamma
) {
    float x1 = v0.x - v2.x;
    float x2 = v2.x - v1.x;
    float x3 = px - v2.x;
    float y1 = v0.y - v2.y;
    float y2 = v1.y - v2.y;
    float y3 = py - v2.y;
    float det = x1 * y2 + y1 * x2;
    if (det == 0.0f) {
        alpha = -1.0f; beta = -1.0f; gamma = -1.0f;
        return;
    }
    float norm = 1.0f / det;
    alpha = norm * (x2 * y3 + y2 * x3);
    beta  = norm * (x1 * y3 - y1 * x3);
    gamma = 1.0f - alpha - beta;
}

CUDA_HD CUDA_FORCEINLINE bool intersect_cylinder(
    float3 s, float3 d, float r_out, float z_min, float z_max,
    float t_max_limit, float &t_enter, float &t_exit
) {
    float t0 = 0.0f;
    float t1 = t_max_limit;

    if (fabsf(d.z) < 1e-12f) {
        if (s.z < z_min || s.z > z_max) return false;
    } else {
        float tz0 = (z_min - s.z) / d.z;
        float tz1 = (z_max - s.z) / d.z;
        if (tz0 > tz1) { float tmp = tz0; tz0 = tz1; tz1 = tmp; }
        t0 = fmax_f(t0, tz0);
        t1 = fmin_f(t1, tz1);
        if (t0 >= t1) return false;
    }

    float a = d.x * d.x + d.y * d.y;
    float b = 2.0f * (s.x * d.x + s.y * d.y);
    float c = s.x * s.x + s.y * s.y - r_out * r_out;

    if (a < 1e-12f) {
        if (c > 0.0f) return false;
    } else {
        float disc = b * b - 4.0f * a * c;
        if (disc <= 0.0f) return false;
        float sq = sqrtf(disc);
        float inv2a = 0.5f / a;
        float tr0 = (-b - sq) * inv2a;
        float tr1 = (-b + sq) * inv2a;
        t0 = fmax_f(t0, tr0);
        t1 = fmin_f(t1, tr1);
        if (t0 >= t1) return false;
    }

    t_enter = t0;
    t_exit = t1;
    return true;
}

CUDA_HD CUDA_FORCEINLINE float box_exit_distance(
    float px, float py, float pz, float r2,
    float dx, float dy, float dz, float ar,
    float r0, float r1, float z0, float z1
) {
    float du_z;
    if (dz > 1e-12f)       du_z = (z1 - pz) / dz;
    else if (dz < -1e-12f) du_z = (z0 - pz) / dz;
    else                   du_z = 1e30f;

    float du_r = 1e30f;
    if (ar > 1e-12f) {
        float br = px * dx + py * dy;
        float q1 = r1 * r1 - r2;
        if (q1 <= 0.0f) {
            du_r = 0.0f;
        } else {
            float disc = br * br + ar * q1;
            float sq = sqrtf(fmax_f(0.0f, disc));
            du_r = (br >= 0.0f) ? (q1 / (br + sq)) : ((-br + sq) / ar);
        }
        if (r0 > 0.0f && br < 0.0f) {
            float q0 = r2 - r0 * r0;
            if (q0 <= 0.0f) {
                du_r = 0.0f;
            } else {
                float disc0 = br * br - ar * q0;
                if (disc0 > 0.0f) {
                    float du_in = q0 / (-br + sqrtf(disc0));
                    if (du_in < du_r) du_r = du_in;
                }
            }
        }
    }
    return fmax_f(0.0f, fmin_f(du_z, du_r));
}

CUDA_HD CUDA_FORCEINLINE void edge_inward_line(
    float2 va, float2 vb, float2 vc, float &nr, float &nz, float &c
) {
    float2 e = vb - va;
    float2 n = make_f2(-e.y, e.x);
    if (dot2(n, vc - va) < 0.0f) n = -n;
    float inv_l = rsqrt_f(fmax_f(1e-20f, dot2(n, n)));
    n *= inv_l;
    nr = n.x;
    nz = n.y;
    c = dot2(n, va);
}

CUDA_HD CUDA_FORCEINLINE float intersect_edge_exit(
    float pz, float r2, float br, float ar, float dz,
    float nr, float nz, float c, float u_max
) {
    float best = 1e30f;

    if (fabsf(nr) < 1e-7f) {
        float denom = nz * dz;
        if (denom < -1e-12f) {
            float u = (c - nz * pz) / denom;
            if (u >= 0.0f && u <= u_max) best = u;
        }
        return best;
    }

    float alpha = c - nz * pz;
    float beta  = -nz * dz;
    float nr2   = nr * nr;

    float A = nr2 * ar - beta * beta;
    float B = nr2 * br - alpha * beta;
    float C = nr2 * r2 - alpha * alpha;

    float roots[2];
    int n_roots = 0;

    if (fabsf(A) < 1e-9f * (1.0f + fabsf(B) + fabsf(C))) {
        if (fabsf(B) > 1e-12f) {
            roots[n_roots++] = -C / (2.0f * B);
        }
    } else {
        float disc = B * B - A * C;
        if (disc >= 0.0f) {
            float sq = sqrtf(disc);
            float q = (B >= 0.0f) ? -(B + sq) : -(B - sq);
            roots[n_roots++] = q / A;
            if (fabsf(q) > 1e-12f) {
                roots[n_roots++] = C / q;
            }
        }
    }

    for (int i = 0; i < n_roots; ++i) {
        float u = roots[i];
        if (u < -1e-6f || u > u_max) continue;
        float u_clamped = fmax_f(0.0f, u);
        if (nr * (alpha + beta * u_clamped) < -1e-4f) continue;
        float r2_u = fmax_f(1e-12f, r2 + u_clamped * (2.0f * br + u_clamped * ar));
        float deriv = nr * (br + ar * u_clamped) * rsqrt_f(r2_u) + nz * dz;
        if (deriv < 0.0f && u_clamped < best) {
            best = u_clamped;
        }
    }
    return best;
}

CUDA_HD CUDA_FORCEINLINE float intersect_boundary_segment_entry(
    float pz, float r2, float br, float ar, float dz,
    float2 va, float2 vb, float nr, float nz, float c, float seg_len2, float u_max
) {
    float best = 1e30f;
    float roots[2];
    int n_roots = 0;

    if (fabsf(nr) < 1e-7f) {
        float denom = nz * dz;
        if (denom > 1e-12f) {
            roots[n_roots++] = (c - nz * pz) / denom;
        }
    } else {
        float alpha = c - nz * pz;
        float beta  = -nz * dz;
        float nr2   = nr * nr;

        float A = nr2 * ar - beta * beta;
        float B = nr2 * br - alpha * beta;
        float C = nr2 * r2 - alpha * alpha;

        if (fabsf(A) < 1e-9f * (1.0f + fabsf(B) + fabsf(C))) {
            if (fabsf(B) > 1e-12f) {
                roots[n_roots++] = -C / (2.0f * B);
            }
        } else {
            float disc = B * B - A * C;
            if (disc >= 0.0f) {
                float sq = sqrtf(disc);
                float q = (B >= 0.0f) ? -(B + sq) : -(B - sq);
                roots[n_roots++] = q / A;
                if (fabsf(q) > 1e-12f) {
                    roots[n_roots++] = C / q;
                }
            }
        }
    }

    float2 seg = vb - va;
    float eps_s = 1e-4f * seg_len2;

    for (int i = 0; i < n_roots; ++i) {
        float u = roots[i];
        if (u <= 1e-7f || u > u_max) continue;
        if (fabsf(nr) >= 1e-7f) {
            float alpha = c - nz * pz;
            float beta  = -nz * dz;
            if (nr * (alpha + beta * u) < -1e-4f) continue;
        }
        float r2_u = fmax_f(1e-12f, r2 + u * (2.0f * br + u * ar));
        float r_u = sqrtf(r2_u);
        float deriv = nr * (br + ar * u) / r_u + nz * dz;
        if (deriv <= 0.0f) continue;

        float z_u = pz + dz * u;
        float proj = dot2(make_f2(r_u, z_u) - va, seg);
        if (proj >= -eps_s && proj <= seg_len2 + eps_s && u < best) {
            best = u;
        }
    }
    return best;
}

// ============================================================================
// Shared Scene / Kernel Parameter Structs (100% parity with metal_backend.mm)
// ============================================================================
struct alignas(16) InstanceInfo {
    uint32_t mesh_id;
    uint32_t material_id;
    uint32_t smoothing;
    uint32_t has_vnormals;
    float4   nmat_row0;
    float4   nmat_row1;
    float4   nmat_row2;
};

struct alignas(16) MeshInfo {
    uint32_t vertex_offset;
    uint32_t tri_offset;
    uint32_t vnorm_offset;
    uint32_t vnorm_tri_offset;
};

struct alignas(16) MaterialInfo {
    uint32_t type;
    float    roughness;
    uint32_t nk_offset;
    uint32_t pad;
};

struct alignas(16) GPUParams {
    float4 cam_origin_sx;
    float4 cam_right_sy;
    float4 cam_up_delta;
    float4 cam_fwd_sens;

    uint32_t nx;
    uint32_t ny;
    uint32_t spp;
    uint32_t sample_offset;

    uint32_t max_depth;
    uint32_t extinction_min_depth;
    float    extinction_prob;
    uint32_t n_channels;

    uint32_t output_mode;
    uint32_t obs_type;
    uint32_t seed;
    uint32_t pad_a;

    uint32_t has_plasma;
    uint32_t grid_dim;
    float    cyl_r_out;
    float    cyl_r_in;

    float    cyl_z_min;
    float    cyl_z_max;
    uint32_t bgrid_dim;
    uint32_t pad0;

    float    mesh_r_min;
    float    mesh_r_max;
    float    mesh_z_min;
    float    mesh_z_max;

    float4 w2p_row0;
    float4 w2p_row1;
    float4 w2p_row2;
};

struct alignas(16) ChordGeom {
    float4 origin_rad;
    float4 right_cos;
    float4 up_type;
    float4 fwd_sens;
};

struct alignas(16) SpectralParams {
    uint32_t cur_samples;
    uint32_t sample_offset;
    uint32_t bins;
    uint32_t n_chords;

    float    min_wavelength;
    float    max_wavelength;
    float    delta_wavelength;
    uint32_t seed;

    uint32_t max_depth;
    uint32_t extinction_min_depth;
    float    extinction_prob;
    uint32_t has_plasma;

    uint32_t n_lines;
    uint32_t has_continuum;
    uint32_t has_bfield;
    uint32_t grid_dim;

    float    cyl_r_out;
    float    cyl_z_min;
    float    cyl_z_max;
    uint32_t bgrid_dim;

    float    mesh_r_min;
    float    mesh_r_max;
    float    mesh_z_min;
    float    mesh_z_max;

    float4 w2p_row0;
    float4 w2p_row1;
    float4 w2p_row2;

    uint32_t n_beams;
    uint32_t pad_b0;
    uint32_t pad_b1;
    uint32_t pad_b2;

    float4 cam_origin_sx;
    float4 cam_right_sy;
    float4 cam_up_delta;
    float4 cam_fwd_sens;
};

struct alignas(16) LineMeta {
    float    wavelength;
    uint32_t lineshape_type;
    uint32_t zeeman_pol;
    float    alpha;
};

struct alignas(16) BeamMeta {
    float4 w2b_row0;
    float4 w2b_row1;
    float4 w2b_row2;
    float4 b2p_rot0;
    float4 b2p_rot1;
    float4 b2p_rot2;
    float4 geom_params;
    uint4  dims;
    uint4  offsets_a;
    uint4  offsets_b;
};

struct alignas(16) BeamLineMeta {
    float    wavelength;
    uint32_t lineshape_type;
    uint32_t zeeman_pol;
    float    alpha;
    uint32_t slot0_off_f4;
    uint32_t slot1_off_f4;
    uint32_t flags;
    uint32_t pad;
};

struct alignas(16) ReduceSpectraParams {
    uint32_t cur_samples;
    uint32_t bins;
    uint32_t n_filters;
    uint32_t n_chords;
};

struct alignas(16) OpticalParams {
    float4 cam_origin_sx;
    float4 cam_right_sy;
    float4 cam_up_delta;
    float4 cam_fwd_sens;

    uint32_t n_tasks;
    uint32_t cur_spp;
    uint32_t sample_offset;
    uint32_t max_depth;

    uint32_t extinction_min_depth;
    uint32_t importance_sampling;
    uint32_t n_imp_spheres;
    uint32_t seed;

    float    extinction_prob;
    float    important_path_weight;
    uint32_t slice_id;
    uint32_t pad0;
};

struct alignas(16) OpticalMaterialInfo {
    uint32_t type;
    uint32_t flags;
    float    p0;
    float    p1;
    float    p2;
    float    pad0;
    float    pad1;
    float    pad2;
};

struct alignas(16) OpticalHeroParams {
    float4 cam_origin_sx;
    float4 cam_right_sy;
    float4 cam_up_delta;
    float4 cam_fwd_sens;

    uint32_t n_tasks;
    uint32_t cur_spp;
    uint32_t sample_offset;
    uint32_t max_depth;

    uint32_t extinction_min_depth;
    uint32_t importance_sampling;
    uint32_t n_imp_spheres;
    uint32_t seed;

    float    extinction_prob;
    float    important_path_weight;
    uint32_t n_bins;
    uint32_t pad0;

    uint4 bin_offsets;
};

struct alignas(16) ImportanceSphere {
    float4 center_rad;
    float  norm_weight;
    float  cdf;
    float  pad0;
    float  pad1;
};

// Shared surface normal computation (for plasma & spectral kernels)
CUDA_HD CUDA_FORCEINLINE void compute_hit_normals(
    const InstanceInfo &inst,
    const MeshInfo &mi,
    uint32_t primitive_id,
    float2 bc,
    const float3 *verts_3d,
    const uint3  *tris_3d,
    const float3 *vnorms_3d,
    const uint3  *vnorm_tris,
    float3 wo,
    float3 &g_world,
    float3 &n_world
) {
    uint3 tri = tris_3d[mi.tri_offset + primitive_id];
    float3 v0 = verts_3d[mi.vertex_offset + tri.x];
    float3 v1 = verts_3d[mi.vertex_offset + tri.y];
    float3 v2 = verts_3d[mi.vertex_offset + tri.z];

    float3 g_local = normalize3(cross3(v1 - v0, v2 - v0));
    float3 n_local = g_local;
    if (inst.smoothing && inst.has_vnormals) {
        uint3 ntri = vnorm_tris[mi.vnorm_tri_offset + primitive_id];
        float3 n0 = vnorms_3d[mi.vnorm_offset + ntri.x];
        float3 n1 = vnorms_3d[mi.vnorm_offset + ntri.y];
        float3 n2 = vnorms_3d[mi.vnorm_offset + ntri.z];
        float w0 = 1.0f - bc.x - bc.y;
        float3 interp = w0 * n0 + bc.x * n1 + bc.y * n2;
        float ilen = length3(interp);
        if (ilen > 1e-8f) n_local = interp / ilen;
    }

    g_world = normalize3(make_f3(
        dot3(f4_xyz(inst.nmat_row0), g_local),
        dot3(f4_xyz(inst.nmat_row1), g_local),
        dot3(f4_xyz(inst.nmat_row2), g_local)
    ));
    n_world = normalize3(make_f3(
        dot3(f4_xyz(inst.nmat_row0), n_local),
        dot3(f4_xyz(inst.nmat_row1), n_local),
        dot3(f4_xyz(inst.nmat_row2), n_local)
    ));

    if (dot3(g_world, wo) < 0.0f) g_world = -g_world;
    if (dot3(n_world, wo) < 0.0f) n_world = -n_world;
}

} // namespace cherab_cuda
