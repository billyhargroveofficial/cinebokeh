#pragma once

// Zero-header-dependency fixed-width types for standalone NVRTC compilation (no MSVC/CUDA SDK headers needed)
typedef unsigned char      uint8_t;
typedef unsigned short     uint16_t;
typedef unsigned int       uint32_t;
typedef unsigned long long uint64_t;

static __device__ __forceinline__ uint16_t f32_to_f16_bits(float v) {
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return h;
}

static __device__ __forceinline__ float f16_bits_to_f32(uint16_t h) {
    float v;
    asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(h));
    return v;
}

static __device__ __forceinline__ uint2 pack_half4(float x, float y, float z, float w) {
    uint32_t lo = uint32_t(f32_to_f16_bits(x)) | (uint32_t(f32_to_f16_bits(y)) << 16);
    uint32_t hi = uint32_t(f32_to_f16_bits(z)) | (uint32_t(f32_to_f16_bits(w)) << 16);
    return make_uint2(lo, hi);
}

static __device__ __forceinline__ float4 unpack_half4(uint2 pk) {
    return make_float4(
        f16_bits_to_f32(uint16_t(pk.x & 0xFFFFu)),
        f16_bits_to_f32(uint16_t(pk.x >> 16)),
        f16_bits_to_f32(uint16_t(pk.y & 0xFFFFu)),
        f16_bits_to_f32(uint16_t(pk.y >> 16))
    );
}

// 16-byte aligned optical & pipeline parameters uploaded to __constant__ memory.
// Must match cinebokeh.presets.LensParamsStruct field-for-field and byte-for-byte.
struct alignas(16) LensParams {
    // Frame & thin-lens geometry
    int   w_full;
    int   h_full;
    int   w_half;
    int   h_half;

    float cx_half;
    float cy_half;
    float inv_half_diag;
    float focal_length_mm;

    float sensor_width_mm;
    float f_stop;
    float focus_dist_m;
    float deadzone_diopters;

    float max_coc_half_px;
    int   blade_count;
    float blade_roundness;
    float blade_rotation_rad;

    float anamorphic_squeeze;
    float sa_strength;
    float sa_rim_radius;
    float sa_rim_sigma;

    float onion_strength;
    float onion_freq;
    float catseye_strength;
    float catseye_clear_radius;

    float catseye_gamma;
    float catseye_barrel_radius;
    float catseye_rear_balance;
    float swirl_strength;

    float loca_strength;
    float loca_kappa_r;
    float loca_kappa_g;
    float loca_kappa_b;

    float laca_strength;
    float laca_max_shift_4k_px;
    float laca_gamma;
    float hdr_pop_threshold;

    float hdr_pop_gain;
    float fg_guard_radius_px;
    float fg_unmix_lambda;
    float fg_backrest_max_coc_4k;

    float grain_amount;
    uint32_t frame_index;
    int   bypass_bokeh;
    int   enable_dither;
};

// Official Apple Log / Apple Log 2 transfer constants (Apple Log Profile / ASWF OCIO)
static __device__ __forceinline__ float apple_log2_eotf(float p) {
    constexpr float R0    = -0.05641088f;
    constexpr float C     = 47.28711236f;
    constexpr float BETA  = 0.00964052f;
    constexpr float GAMMA = 0.08550479f;
    constexpr float DELTA = 0.69336945f;
    constexpr float PT    = 0.2085686274247347f; // C * (0.01 - R0)^2
    if (p < 0.0f) {
        return R0;
    } else if (p < PT) {
        return sqrtf(p / C) + R0;
    } else {
        return exp2f((p - DELTA) / GAMMA) - BETA;
    }
}

static __device__ __forceinline__ float apple_log2_oetf(float r) {
    constexpr float R0    = -0.05641088f;
    constexpr float RT    = 0.01f;
    constexpr float C     = 47.28711236f;
    constexpr float BETA  = 0.00964052f;
    constexpr float GAMMA = 0.08550479f;
    constexpr float DELTA = 0.69336945f;
    if (r < R0) {
        return 0.0f;
    } else if (r < RT) {
        float d = r - R0;
        return C * d * d;
    } else {
        return GAMMA * log2f(r + BETA) + DELTA;
    }
}
