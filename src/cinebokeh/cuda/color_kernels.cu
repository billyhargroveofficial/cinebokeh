// Pass 1 & Pass 4b: Strict IEEE-754 FP32 Apple Log 2 <-> Linear Apple Wide Gamut kernels.
// COMPILE WITHOUT --use_fast_math so identity roundtrip is 0-code bit-exact.
#include "lens_params.cuh"

static __device__ __forceinline__ uint32_t pcg_hash(uint32_t v) {
    uint32_t state = v * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

static __device__ __forceinline__ float tpdf_dither(int x, int y, uint32_t frame, uint32_t ch) {
    uint32_t seed = uint32_t(x) * 1973u + uint32_t(y) * 9277u + frame * 26699u + ch * 104729u;
    float u1 = float(pcg_hash(seed) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    float u2 = float(pcg_hash(seed ^ 0x9E3779B9u) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    return (u1 - u2); // [-1, +1] triangular PDF, zero mean
}

// Pass 1: yuv422p10le (tv range, bt2020nc) -> Linear Float32 AppleWG (float4 RGBA)
// Preserves negative floor R_0 = -0.05641088 AND superwhites above Y=940 (up to 1023).
extern "C" __global__ void yuv422p10le_to_linear_applewg(
    const uint16_t* __restrict__ y_plane,
    const uint16_t* __restrict__ u_plane,
    const uint16_t* __restrict__ v_plane,
    float4*         __restrict__ out_lin,
    int W,
    int H
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int hw = W >> 1;
    int j = x >> 1;
    int row_uv = y * hw;

    float Y_code = float(y_plane[y * W + x]);
    float U_code, V_code;
    if ((x & 1) == 0) {
        U_code = float(u_plane[row_uv + j]);
        V_code = float(v_plane[row_uv + j]);
    } else {
        int j1 = min(j + 1, hw - 1);
        U_code = 0.5f * (float(u_plane[row_uv + j]) + float(u_plane[row_uv + j1]));
        V_code = 0.5f * (float(v_plane[row_uv + j]) + float(v_plane[row_uv + j1]));
    }

    float Yp = (Y_code - 64.0f) * (1.0f / 876.0f);
    float Cb = (U_code - 512.0f) * (1.0f / 896.0f);
    float Cr = (V_code - 512.0f) * (1.0f / 896.0f);

    // Exact ITU-R BT.2020 NCL inverse (Kr=0.2627, Kg=0.6780, Kb=0.0593)
    float Pr = Yp + 1.47460000f * Cr;
    float Pg = Yp - 0.1645531268f * Cb - 0.5713531268f * Cr;
    float Pb = Yp + 1.88140000f * Cb;

    float R = apple_log2_eotf(Pr);
    float G = apple_log2_eotf(Pg);
    float B = apple_log2_eotf(Pb);

    out_lin[y * W + x] = make_float4(R, G, B, 1.0f);
}

// Pass 4b: Linear Float32 AppleWG (float4 RGBA) -> yuv422p10le (tv range, bt2020nc)
// Uses exact inverse cosited chroma on sharp pixels (0-code identity roundtrip) and
// [0.25, 0.5, 0.25] left-sited anti-aliased chroma filter on defocused pixels (coc > 0).
extern "C" __global__ void linear_applewg_to_yuv422p10le(
    const float4* __restrict__ in_lin,
    const float*  __restrict__ blur_weight_4k, // optional nullptr -> exact identity chroma
    uint16_t*     __restrict__ y_plane,
    uint16_t*     __restrict__ u_plane,
    uint16_t*     __restrict__ v_plane,
    int W,
    int H,
    int enable_dither,
    uint32_t frame_index
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    auto rgb_to_ycbcr = [&](int sx, int sy, float& Yp, float& Cb, float& Cr) {
        sx = min(max(sx, 0), W - 1);
        float4 lin = in_lin[sy * W + sx];
        float Pr = apple_log2_oetf(lin.x);
        float Pg = apple_log2_oetf(lin.y);
        float Pb = apple_log2_oetf(lin.z);
        Yp = 0.2627f * Pr + 0.6780f * Pg + 0.0593f * Pb;
        Cb = (Pb - Yp) * (1.0f / 1.88140000f);
        Cr = (Pr - Yp) * (1.0f / 1.47460000f);
    };

    float Yp, Cb, Cr;
    rgb_to_ycbcr(x, y, Yp, Cb, Cr);

    float dy = enable_dither ? (0.5f * tpdf_dither(x, y, frame_index, 0u)) : 0.0f;
    float y_f = rintf(876.0f * Yp + 64.0f + dy);
    int y_i = min(max(int(y_f), 0), 1023);
    y_plane[y * W + x] = uint16_t(y_i);

    if ((x & 1) == 0) {
        int j = x >> 1;
        int hw = W >> 1;
        float use_aa = (blur_weight_4k != nullptr) ? blur_weight_4k[y * W + x] : 0.0f;
        float Cb_out = Cb;
        float Cr_out = Cr;
        if (use_aa > 0.05f) {
            float Yl, Cbl, Crl, Yr, Cbr, Crr;
            rgb_to_ycbcr(x - 1, y, Yl, Cbl, Crl);
            rgb_to_ycbcr(x + 1, y, Yr, Cbr, Crr);
            float Cb_aa = 0.25f * Cbl + 0.50f * Cb + 0.25f * Cbr;
            float Cr_aa = 0.25f * Crl + 0.50f * Cr + 0.25f * Crr;
            float t = fminf(fmaxf(use_aa, 0.0f), 1.0f);
            Cb_out = (1.0f - t) * Cb + t * Cb_aa;
            Cr_out = (1.0f - t) * Cr + t * Cr_aa;
        }
        float du = enable_dither ? (0.5f * tpdf_dither(j, y, frame_index, 1u)) : 0.0f;
        float dv = enable_dither ? (0.5f * tpdf_dither(j, y, frame_index, 2u)) : 0.0f;
        int u_i = min(max(int(rintf(896.0f * Cb_out + 512.0f + du)), 0), 1023);
        int v_i = min(max(int(rintf(896.0f * Cr_out + 512.0f + dv)), 0), 1023);
        u_plane[y * hw + j] = uint16_t(u_i);
        v_plane[y * hw + j] = uint16_t(v_i);
    }
}

// Fast GPU Linear AppleWG -> display-referred sRGB [0, 1] CHW proxy for Depth Pro 2 & MatAnyone-E.
// Uses soft filmic rolloff so neural models see natural contrast without clipping faces or highlights.
extern "C" __global__ void linear_applewg_to_srgb_chw(
    const float4* __restrict__ in_lin,
    float*        __restrict__ out_chw, // (3, H_out, W_out)
    int W_in,
    int H_in,
    int W_out,
    int H_out,
    float exposure_scale
) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= W_out || oy >= H_out) return;

    // Bilinear sample from 4K linear buffer
    float fx = ((float(ox) + 0.5f) * float(W_in) / float(W_out)) - 0.5f;
    float fy = ((float(oy) + 0.5f) * float(H_in) / float(H_out)) - 0.5f;
    int x0 = min(max(int(floorf(fx)), 0), W_in - 1);
    int y0 = min(max(int(floorf(fy)), 0), H_in - 1);
    int x1 = min(x0 + 1, W_in - 1);
    int y1 = min(y0 + 1, H_in - 1);
    float tx = fminf(fmaxf(fx - float(x0), 0.0f), 1.0f);
    float ty = fminf(fmaxf(fy - float(y0), 0.0f), 1.0f);

    float4 c00 = in_lin[y0 * W_in + x0];
    float4 c10 = in_lin[y0 * W_in + x1];
    float4 c01 = in_lin[y1 * W_in + x0];
    float4 c11 = in_lin[y1 * W_in + x1];

    auto bilerp = [&](float a00, float a10, float a01, float a11) {
        float top = a00 + (a10 - a00) * tx;
        float bot = a01 + (a11 - a01) * tx;
        return top + (bot - top) * ty;
    };

    float r = fmaxf(bilerp(c00.x, c10.x, c01.x, c11.x) * exposure_scale, 0.0f);
    float g = fmaxf(bilerp(c00.y, c10.y, c01.y, c11.y) * exposure_scale, 0.0f);
    float b = fmaxf(bilerp(c00.z, c10.z, c01.z, c11.z) * exposure_scale, 0.0f);

    // Filmic ACES-inspired highlight rolloff (Krzysztof Narkowicz fit) + sRGB gamma
    auto to_srgb = [](float v) {
        float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
        float tm = (v * (a * v + b)) / (v * (c * v + d) + e);
        tm = fminf(fmaxf(tm, 0.0f), 1.0f);
        return (tm <= 0.0031308f) ? (12.92f * tm) : (1.055f * powf(tm, 1.0f / 2.4f) - 0.055f);
    };

    int plane = W_out * H_out;
    int idx = oy * W_out + ox;
    out_chw[0 * plane + idx] = to_srgb(r);
    out_chw[1 * plane + idx] = to_srgb(g);
    out_chw[2 * plane + idx] = to_srgb(b);
}
