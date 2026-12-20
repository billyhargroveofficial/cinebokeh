// Zero-header NVRTC CUDA C++ Physical Film Optics:
//   1. Black Pro-Mist (1/8 & 1/4) via shared 5-level Jimenez (2014) FP16 MIP pyramid
//   2. Pure Linear 3-Gaussian Exponential Halation (golden-orange core + crimson skirt, 0.0000 flat-field shift)
//   3. Exact Discrete Nyquist-Matched 3-tap Kodak 5219 Micro-MTF fused in 18x18 __shared__ tile
//   4. Stateless Deterministic 35mm Silver-Halide Film Grain (Kodak 5219 skewed bell + L2-norm dye clouds)
#include "lens_params.cuh"

static __device__ __forceinline__ float4 clamp_pos_lin(float4 v) {
    // Clamp negative Apple Log 2 sensor floor strictly inside scatter pyramid inputs
    return make_float4(fmaxf(v.x, 0.0f), fmaxf(v.y, 0.0f), fmaxf(v.z, 0.0f), 1.0f);
}

// 1a. Jimenez (2014) 13-tap box-tent downsample 4K float4 -> 1080p half4 (optional light Karis <= 0.02)
extern "C" __global__ void k_optics_down_l1(
    const float4* __restrict__ in_lin_4k,
    uint2*        __restrict__ out_l1_fp16,
    int W_in, int H_in, int W_out, int H_out, float karis_kappa
) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= W_out || oy >= H_out) return;

    int cx = ox * 2, cy = oy * 2;
    auto rd = [&](int sx, int sy) -> float4 {
        sx = min(max(sx, 0), W_in - 1);
        sy = min(max(sy, 0), H_in - 1);
        return clamp_pos_lin(in_lin_4k[sy * W_in + sx]);
    };

    // 5 overlapping 2x2 sub-boxes (center weight 0.5, 4 corners weight 0.125 each)
    auto box2 = [&](int x0, int y0) -> float4 {
        float4 a = rd(x0, y0), b = rd(x0 + 1, y0), c = rd(x0, y0 + 1), d = rd(x0 + 1, y0 + 1);
        return make_float4(0.25f * (a.x + b.x + c.x + d.x),
                           0.25f * (a.y + b.y + c.y + d.y),
                           0.25f * (a.z + b.z + c.z + d.z), 1.0f);
    };

    float4 b0 = box2(cx, cy);
    float4 b1 = box2(cx - 1, cy - 1);
    float4 b2 = box2(cx + 1, cy - 1);
    float4 b3 = box2(cx - 1, cy + 1);
    float4 b4 = box2(cx + 1, cy + 1);

    auto kw = [&](float4 c, float base_w) -> float {
        if (karis_kappa <= 1e-6f) return base_w;
        float lum = fmaxf(0.27048129f * c.x + 0.81603726f * c.y - 0.08651855f * c.z, 0.0f);
        return base_w / (1.0f + karis_kappa * lum);
    };
    float w0 = kw(b0, 0.500f), w1 = kw(b1, 0.125f), w2 = kw(b2, 0.125f), w3 = kw(b3, 0.125f), w4 = kw(b4, 0.125f);
    float inv_w = 1.0f / (w0 + w1 + w2 + w3 + w4);

    float r = (w0 * b0.x + w1 * b1.x + w2 * b2.x + w3 * b3.x + w4 * b4.x) * inv_w;
    float g = (w0 * b0.y + w1 * b1.y + w2 * b2.y + w3 * b3.y + w4 * b4.y) * inv_w;
    float b = (w0 * b0.z + w1 * b1.z + w2 * b2.z + w3 * b3.z + w4 * b4.z) * inv_w;
    out_l1_fp16[oy * W_out + ox] = pack_half4(r, g, b, 1.0f);
}

// 1b. Progressive half4 -> half4 tent downsample (L1->L2->L3->L4->L5)
extern "C" __global__ void k_optics_down_fp16(
    const uint2* __restrict__ src,
    uint2*       __restrict__ dst,
    int Ws, int Hs, int Wd, int Hd
) {
    int dx = blockIdx.x * blockDim.x + threadIdx.x;
    int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= Wd || dy >= Hd) return;

    static constexpr float k4[4] = {0.125f, 0.375f, 0.375f, 0.125f};
    int bx = dx * 2 - 1, by = dy * 2 - 1;
    float ar = 0.0f, ag = 0.0f, ab = 0.0f;
    for (int j = 0; j < 4; ++j) {
        int sy = min(max(by + j, 0), Hs - 1);
        float wy = k4[j];
        for (int i = 0; i < 4; ++i) {
            int sx = min(max(bx + i, 0), Ws - 1);
            float4 c = unpack_half4(src[sy * Ws + sx]);
            float w = wy * k4[i];
            ar += c.x * w; ag += c.y * w; ab += c.z * w;
        }
    }
    dst[dy * Wd + dx] = pack_half4(ar, ag, ab, 1.0f);
}

// 1c. Progressive weighted 3x3 tent upsample for Black Pro-Mist pyramid (warm rim / cool core)
extern "C" __global__ void k_optics_bpm_up(
    const uint2* __restrict__ fine_lvl,
    const uint2* __restrict__ coarse_acc, // nullptr at coarsest level
    uint2*       __restrict__ out_acc,
    int Wf, int Hf, int Wc, int Hc,
    float wr, float wg, float wb
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= Wf || y >= Hf) return;

    float4 f = unpack_half4(fine_lvl[y * Wf + x]);
    float r = f.x * wr, g = f.y * wg, b = f.z * wb;

    if (coarse_acc != nullptr) {
        float cx = ((float(x) + 0.5f) * float(Wc) / float(Wf)) - 0.5f;
        float cy = ((float(y) + 0.5f) * float(Hc) / float(Hf)) - 0.5f;
        int ix = int(floorf(cx)), iy = int(floorf(cy));
        float tx = cx - float(ix), ty = cy - float(iy);

        auto samp = [&](float fx, float fy) -> float4 {
            fx = fminf(fmaxf(fx, 0.0f), float(Wc - 1));
            fy = fminf(fmaxf(fy, 0.0f), float(Hc - 1));
            int x0 = int(floorf(fx)), y0 = int(floorf(fy));
            int x1 = min(x0 + 1, Wc - 1), y1 = min(y0 + 1, Hc - 1);
            float lx = fx - float(x0), ly = fy - float(y0);
            float4 c00 = unpack_half4(coarse_acc[y0 * Wc + x0]);
            float4 c10 = unpack_half4(coarse_acc[y0 * Wc + x1]);
            float4 c01 = unpack_half4(coarse_acc[y1 * Wc + x0]);
            float4 c11 = unpack_half4(coarse_acc[y1 * Wc + x1]);
            auto bl = [&](float a, float b_, float c_, float d_) {
                return (a + (b_ - a) * lx) * (1.0f - ly) + (c_ + (d_ - c_) * lx) * ly;
            };
            return make_float4(bl(c00.x, c10.x, c01.x, c11.x),
                               bl(c00.y, c10.y, c01.y, c11.y),
                               bl(c00.z, c10.z, c01.z, c11.z), 1.0f);
        };
        // 3x3 tent via 4 bilinear taps (+/- 0.5)
        float4 t0 = samp(cx - 0.5f, cy - 0.5f);
        float4 t1 = samp(cx + 0.5f, cy - 0.5f);
        float4 t2 = samp(cx - 0.5f, cy + 0.5f);
        float4 t3 = samp(cx + 0.5f, cy + 0.5f);
        r += 0.25f * (t0.x + t1.x + t2.x + t3.x);
        g += 0.25f * (t0.y + t1.y + t2.y + t3.y);
        b += 0.25f * (t0.z + t1.z + t2.z + t3.z);
    }
    out_acc[y * Wf + x] = pack_half4(r, g, b, 1.0f);
}

// 2. Separable Gaussian blur on FP16 half4 (horizontal & vertical) for 3-Gaussian exponential halation
extern "C" __global__ void k_gauss_fp16_h(
    const uint2* __restrict__ src,
    uint2*       __restrict__ dst,
    int W, int H, float sigma, int radius
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    float inv_2s2 = 1.0f / fmaxf(2.0f * sigma * sigma, 1e-5f);
    float ar = 0.0f, ag = 0.0f, ab = 0.0f, ws = 0.0f;
    int row = y * W;
    for (int dx = -radius; dx <= radius; ++dx) {
        int sx = min(max(x + dx, 0), W - 1);
        float w = expf(-float(dx * dx) * inv_2s2);
        float4 c = unpack_half4(src[row + sx]);
        ar += c.x * w; ag += c.y * w; ab += c.z * w; ws += w;
    }
    float inv_w = 1.0f / ws;
    dst[row + x] = pack_half4(ar * inv_w, ag * inv_w, ab * inv_w, 1.0f);
}

extern "C" __global__ void k_gauss_fp16_v(
    const uint2* __restrict__ src,
    uint2*       __restrict__ dst,
    int W, int H, float sigma, int radius
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    float inv_2s2 = 1.0f / fmaxf(2.0f * sigma * sigma, 1e-5f);
    float ar = 0.0f, ag = 0.0f, ab = 0.0f, ws = 0.0f;
    for (int dy = -radius; dy <= radius; ++dy) {
        int sy = min(max(y + dy, 0), H - 1);
        float w = expf(-float(dy * dy) * inv_2s2);
        float4 c = unpack_half4(src[sy * W + x]);
        ar += c.x * w; ag += c.y * w; ab += c.z * w; ws += w;
    }
    float inv_w = 1.0f / ws;
    dst[y * W + x] = pack_half4(ar * inv_w, ag * inv_w, ab * inv_w, 1.0f);
}

static __device__ __forceinline__ float4 bilerp_fp16(
    const uint2* __restrict__ tex, int W, int H, float fx, float fy
) {
    fx = fminf(fmaxf(fx, 0.0f), float(W - 1));
    fy = fminf(fmaxf(fy, 0.0f), float(H - 1));
    int x0 = int(floorf(fx)), y0 = int(floorf(fy));
    int x1 = min(x0 + 1, W - 1), y1 = min(y0 + 1, H - 1);
    float tx = fx - float(x0), ty = fy - float(y0);
    float4 c00 = unpack_half4(tex[y0 * W + x0]);
    float4 c10 = unpack_half4(tex[y0 * W + x1]);
    float4 c01 = unpack_half4(tex[y1 * W + x0]);
    float4 c11 = unpack_half4(tex[y1 * W + x1]);
    auto bl = [&](float a, float b, float c, float d) {
        return (a + (b - a) * tx) * (1.0f - ty) + (c + (d - c) * tx) * ty;
    };
    return make_float4(bl(c00.x, c10.x, c01.x, c11.x),
                       bl(c00.y, c10.y, c01.y, c11.y),
                       bl(c00.z, c10.z, c01.z, c11.z), 1.0f);
}

// 3. Fused 4K Apply: 18x18 __shared__ Discrete Nyquist Micro-MTF + Black Pro-Mist + Linear Halation
// Pure linear energy-conserving halation: E_hal = (E + a * B) / (1 + a) -> 0.0000 flat-field shift!
extern "C" __global__ void k_apply_film_optics_4k(
    const float4* __restrict__ in_lin_4k,
    const uint2*  __restrict__ bpm_l1_1080,  // nullptr if bpm_strength == 0
    const uint2*  __restrict__ hal_g1_1080,  // sigma1 @ 1080p
    const uint2*  __restrict__ hal_g2_540,   // sigma2 @ 540p
    const uint2*  __restrict__ hal_g3_540,   // sigma3 @ 540p
    float4*       __restrict__ out_lin_4k,
    int W, int H, int W2, int H2, int W4, int H4,
    float mtf_a_r, float mtf_a_g, float mtf_a_b,
    float bpm_strength,
    float hal_r, float hal_g, float hal_b
) {
    __shared__ float4 tile[18][18];
    int tx = threadIdx.x, ty = threadIdx.y;
    int gx = blockIdx.x * 16 + tx;
    int gy = blockIdx.y * 16 + ty;

    int tid = ty * 16 + tx;
    int bx0 = blockIdx.x * 16 - 1, by0 = blockIdx.y * 16 - 1;
    for (int idx = tid; idx < 18 * 18; idx += 256) {
        int ly = idx / 18;
        int lx = idx - ly * 18;
        int sx = min(max(bx0 + lx, 0), W - 1);
        int sy = min(max(by0 + ly, 0), H - 1);
        tile[ly][lx] = in_lin_4k[sy * W + sx];
    }
    __syncthreads();
    if (gx >= W || gy >= H) return;

    // 3x3 separable discrete Nyquist-matched Micro-MTF ([a, 1-2a, a] x [a, 1-2a, a])
    auto mtf_ch = [&](float a, int ch) -> float {
        auto gt = [&](int ly, int lx) -> float {
            float4 v = tile[ly][lx];
            return (ch == 0) ? v.x : ((ch == 1) ? v.y : v.z);
        };
        if (a <= 1e-6f) return gt(ty + 1, tx + 1);
        float c = 1.0f - 2.0f * a;
        float row0 = a * gt(ty,     tx) + c * gt(ty,     tx + 1) + a * gt(ty,     tx + 2);
        float row1 = a * gt(ty + 1, tx) + c * gt(ty + 1, tx + 1) + a * gt(ty + 1, tx + 2);
        float row2 = a * gt(ty + 2, tx) + c * gt(ty + 2, tx + 1) + a * gt(ty + 2, tx + 2);
        return a * row0 + c * row1 + a * row2;
    };

    float r = mtf_ch(mtf_a_r, 0);
    float g = mtf_ch(mtf_a_g, 1);
    float b = mtf_ch(mtf_a_b, 2);

    float fx2 = (float(gx) + 0.5f) * 0.5f - 0.5f;
    float fy2 = (float(gy) + 0.5f) * 0.5f - 0.5f;

    // Energy-conserving Black Pro-Mist diffusion: (1 - p_s)*E + p_s*U_1
    if (bpm_strength > 1e-5f && bpm_l1_1080 != nullptr) {
        float4 bpm = bilerp_fp16(bpm_l1_1080, W2, H2, fx2, fy2);
        float om = 1.0f - bpm_strength;
        r = om * r + bpm_strength * bpm.x;
        g = om * g + bpm_strength * bpm.y;
        b = om * b + bpm_strength * bpm.z;
    }

    // Pure linear 3-Gaussian exponential halation (tighter green inner core + deep crimson skirt)
    if ((hal_r > 1e-5f || hal_g > 1e-5f) && hal_g1_1080 != nullptr) {
        float fx4 = (float(gx) + 0.5f) * 0.25f - 0.5f;
        float fy4 = (float(gy) + 0.5f) * 0.25f - 0.5f;
        float4 g1 = bilerp_fp16(hal_g1_1080, W2, H2, fx2, fy2);
        float4 g2 = bilerp_fp16(hal_g2_540,  W4, H4, fx4, fy4);
        float4 g3 = bilerp_fp16(hal_g3_540,  W4, H4, fx4, fy4);

        // Red gets full 3-Gaussian exponential scatter; Green gets tighter golden-orange inner core
        float br = 0.1633f * g1.x + 0.6496f * g2.x + 0.1870f * g3.x;
        float bg = 0.6500f * g1.x + 0.3500f * g2.x; // Red light scattering back into green layer -> orange core!
        float bb = g1.x;

        r = (r + hal_r * br) / (1.0f + hal_r);
        g = (g + hal_g * bg) / (1.0f + hal_g);
        if (hal_b > 1e-5f) {
            b = (b + hal_b * bb) / (1.0f + hal_b);
        }
    }

    out_lin_4k[gy * W + gx] = make_float4(r, g, b, 1.0f);
}

// 4. Stateless 35mm Silver-Halide Film Grain (pcg4d + 20x20 __shared__ L2-norm dye-cloud blur + Kodak 5219 bell)
static __device__ __forceinline__ uint4 pcg4d(uint4 v) {
    v.x = v.x * 1664525u + 1013904223u;
    v.y = v.y * 1664525u + 1013904223u;
    v.z = v.z * 1664525u + 1013904223u;
    v.w = v.w * 1664525u + 1013904223u;
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    v.x ^= v.x >> 16u; v.y ^= v.y >> 16u; v.z ^= v.z >> 16u; v.w ^= v.w >> 16u;
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    return v;
}

static __device__ __forceinline__ float4 pcg4d_gaussian(int gx, int gy, uint32_t frame) {
    uint4 h = pcg4d(make_uint4(uint32_t(gx), uint32_t(gy), frame, 0xA511E9B3u));
    float u1 = fmaxf(float(h.x & 0x00FFFFFFu) * (1.0f / 16777216.0f), 1e-6f);
    float u2 = float(h.y & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    float u3 = fmaxf(float(h.z & 0x00FFFFFFu) * (1.0f / 16777216.0f), 1e-6f);
    float u4 = float(h.w & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    float r1 = sqrtf(-2.0f * logf(u1));
    float r2 = sqrtf(-2.0f * logf(u3));
    return make_float4(r1 * cosf(6.28318531f * u2), r1 * sinf(6.28318531f * u2),
                       r2 * cosf(6.28318531f * u4), r2 * sinf(6.28318531f * u4));
}

// Applied in display [0, 1] RGB (or Log code space) AFTER DRT
extern "C" __global__ void k_silver_halide_grain_4k(
    float4* __restrict__ img_4k, // in-place display RGB [0, 1]
    int W, int H,
    uint32_t frame_index,
    float grain_strength, // typical 35mm 500T = 0.018..0.032, 250D = 0.010..0.018
    float chroma_mix,     // 0.65 = realistic Kodak dye-cloud chroma correlation
    float grain_size_mul  // 1.0 = native 4K Super-35 pitch
) {
    __shared__ float4 s_raw[20][20];
    __shared__ float4 s_hor[20][16];

    int tx = threadIdx.x, ty = threadIdx.y;
    int gx = blockIdx.x * 16 + tx;
    int gy = blockIdx.y * 16 + ty;

    int tid = ty * 16 + tx;
    int bx0 = blockIdx.x * 16 - 2, by0 = blockIdx.y * 16 - 2;
    for (int idx = tid; idx < 20 * 20; idx += 256) {
        int ly = idx / 20;
        int lx = idx - ly * 20;
        s_raw[ly][lx] = pcg4d_gaussian(bx0 + lx, by0 + ly, frame_index);
    }
    __syncthreads();

    // L2-normalized 5-tap separable per-channel dye-cloud blur (R:0.65, G:0.72, B:1.15, Luma:0.75)
    auto make_k5 = [&](float sig, float k[5]) {
        float s = fmaxf(sig * grain_size_mul, 0.20f);
        float inv = 1.0f / (2.0f * s * s);
        float norm2 = 0.0f;
        for (int i = -2; i <= 2; ++i) {
            float v = expf(-float(i * i) * inv);
            k[i + 2] = v;
            norm2 += v * v;
        }
        float inv_n = 1.0f / sqrtf(norm2); // L2 normalization preserves unit variance!
        for (int i = 0; i < 5; ++i) k[i] *= inv_n;
    };
    float kr[5], kg[5], kb[5], kl[5];
    make_k5(0.65f, kr); make_k5(0.72f, kg); make_k5(1.15f, kb); make_k5(0.75f, kl);

    // Horizontal pass over 20 rows x 16 cols
    for (int idx = tid; idx < 20 * 16; idx += 256) {
        int ly = idx / 16;
        int lx = idx - ly * 16;
        float ar = 0.0f, ag = 0.0f, ab = 0.0f, al = 0.0f;
        for (int i = 0; i < 5; ++i) {
            float4 n = s_raw[ly][lx + i];
            ar += kr[i] * n.x; ag += kg[i] * n.y; ab += kb[i] * n.z; al += kl[i] * n.w;
        }
        s_hor[ly][lx] = make_float4(ar, ag, ab, al);
    }
    __syncthreads();
    if (gx >= W || gy >= H || grain_strength <= 1e-6f) return;

    // Vertical pass
    float nr = 0.0f, ng = 0.0f, nb = 0.0f, nl = 0.0f;
    for (int j = 0; j < 5; ++j) {
        float4 h = s_hor[ty + j][tx];
        nr += kr[j] * h.x; ng += kg[j] * h.y; nb += kb[j] * h.z; nl += kl[j] * h.w;
    }

    float4 pix = img_4k[gy * W + gx];
    float y_lum = fminf(fmaxf(0.2126f * pix.x + 0.7152f * pix.y + 0.0722f * pix.z, 0.0f), 1.0f);

    // Kodak 5219 DLT Skewed Bell Density Envelope: E(y) = y^0.55 * (1 - 0.98*y)^0.85 / 0.38225
    // Peaks at y=0.401 (1.00), 0.00 in crushed black, 0.09 in clipped highlights!
    float env = powf(fmaxf(y_lum, 1e-5f), 0.55f) * powf(fmaxf(1.0f - 0.98f * y_lum, 1e-5f), 0.85f) * (1.0f / 0.38225f);
    env = fminf(fmaxf(env, 0.0f), 1.0f);

    float w_luma = sqrtf(fmaxf(1.0f - chroma_mix * chroma_mix, 0.0f));
    float gr = (w_luma * nl + chroma_mix * nr) * 0.85f;
    float gg = (w_luma * nl + chroma_mix * ng) * 1.00f;
    float gb = (w_luma * nl + chroma_mix * nb) * 1.55f;

    float amp = grain_strength * env;
    img_4k[gy * W + gx] = make_float4(
        fminf(fmaxf(pix.x + amp * gr, 0.0f), 1.0f),
        fminf(fmaxf(pix.y + amp * gg, 0.0f), 1.0f),
        fminf(fmaxf(pix.z + amp * gb, 0.0f), 1.0f),
        1.0f
    );
}
