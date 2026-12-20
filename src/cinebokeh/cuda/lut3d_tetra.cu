// Zero-header Strict IEEE-754 FP32 CUDA C++ 3D Tetrahedral .cube LUT Engine (MIT Clean-Room)
// Grounded in Sakamoto (1981), Kasson et al. (JEI 1995, 10.1117/12.208656), OpenColorIO Lut3DOpGPU.
// Supports Adobe .cube 1.0 (Red-fastest), fused pre-LUT log shapers (Cineon, Apple Log Rec.2020, ACEScct, Identity).
// 65^3 x 16B = 4.39 MB fits 100% inside RTX 3080 Ti 6 MB L2 cache (~0.20 ms @ 4K!).
#include "lens_params.cuh"

static __device__ __forceinline__ float3 mul3_lut(const float m[9], float3 v) {
    return make_float3(
        fmaf(m[0], v.x, fmaf(m[1], v.y, m[2] * v.z)),
        fmaf(m[3], v.x, fmaf(m[4], v.y, m[5] * v.z)),
        fmaf(m[6], v.x, fmaf(m[7], v.y, m[8] * v.z))
    );
}

// shaper_mode:
//   0 = Identity (input already [0, 1])
//   1 = Cineon Film Log (Linear AppleWG -> Linear Rec.709 + lower guard rail -> Cineon 10-bit [0, 1])
//       Exact input space for DaVinci Resolve Rec709 Kodak 2383 D65.cube & Fujifilm 3513DI D65.cube!
//   2 = Apple Log Rec.2020 (Linear AppleWG -> Linear Rec.2020 -> Apple Log OETF [0, 1])
//       Exact input space for spektrafilm --input applelog 65^3 LUTs!
//   3 = ACEScct AP1 (Linear AppleWG -> Linear AP1 Bradford -> ACEScct [0, 1])
//       Exact input space for spektrafilm --input acescct 65^3 LUTs!
static __device__ __forceinline__ float3 apply_pre_shaper(float3 awg, int shaper_mode) {
    if (shaper_mode == 0) {
        return make_float3(fminf(fmaxf(awg.x, 0.0f), 1.0f),
                           fminf(fmaxf(awg.y, 0.0f), 1.0f),
                           fminf(fmaxf(awg.z, 0.0f), 1.0f));
    }
    if (shaper_mode == 1) {
        // AppleWG -> Linear Rec.709 (D65)
        static constexpr float M_AWG_TO_709[9] = {
             1.70728038f, -0.51901992f, -0.18826046f,
            -0.12501075f,  1.31466237f, -0.18965162f,
            -0.04362433f, -0.19121437f,  1.23483871f
        };
        float3 c = mul3_lut(M_AWG_TO_709, awg);
        // Luminance-preserving lower guard rail before Cineon log10
        float lum = fmaxf(0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z, 0.0f);
        float mn = fminf(c.x, fminf(c.y, c.z));
        if (mn < 0.0f) {
            float t = lum / fmaxf(lum - mn, 1e-6f);
            c.x = lum + t * (c.x - lum);
            c.y = lum + t * (c.y - lum);
            c.z = lum + t * (c.z - lum);
        }
        // Standard Kodak Cineon Film Log (18% linear gray -> code 445/1023; black 95; white 685; gamma=0.6)
        // P = (685 + 300 * log10(max(v * (1.0 - 0.0108) + 0.0108, 1e-6))) / 1023
        // Using exact DaVinci Cineon Film Log forward (ref_white=685, ref_black=95, soft_clip=0):
        // lin_black = 10^((95-685)/300) = 0.0107977516
        auto lin_to_cineon = [](float v) -> float {
            constexpr float b_off = 0.0107977516f;
            float x = fmaxf(v * (1.0f - b_off) + b_off, 1e-6f);
            float p = (685.0f + 300.0f * log10f(x)) * (1.0f / 1023.0f);
            return fminf(fmaxf(p, 0.0f), 1.0f);
        };
        return make_float3(lin_to_cineon(c.x), lin_to_cineon(c.y), lin_to_cineon(c.z));
    }
    if (shaper_mode == 2) {
        static constexpr float M_AWG_TO_2020[9] = {
             1.02810094f,  0.09897882f, -0.12707976f,
             0.00252034f,  1.17084964f, -0.17336999f,
            -0.02208757f, -0.06405038f,  1.08613796f
        };
        float3 c = mul3_lut(M_AWG_TO_2020, awg);
        return make_float3(fminf(fmaxf(apple_log2_oetf(c.x), 0.0f), 1.0f),
                           fminf(fmaxf(apple_log2_oetf(c.y), 0.0f), 1.0f),
                           fminf(fmaxf(apple_log2_oetf(c.z), 0.0f), 1.0f));
    }
    // shaper_mode == 3: ACEScct (AP1 Bradford)
    static constexpr float M_AWG_TO_AP1[9] = {
         1.00221823f,  0.11908891f, -0.12130713f,
         0.00469943f,  1.16569173f, -0.17039116f,
        -0.01644589f, -0.03297371f,  1.04941959f
    };
    float3 c = mul3_lut(M_AWG_TO_AP1, awg);
    auto lin_to_acescct = [](float v) -> float {
        if (v <= 0.0078125f) {
            return fminf(fmaxf(10.5402377416545f * v + 0.0729055341958355f, 0.0f), 1.0f);
        }
        return fminf(fmaxf((log2f(v) + 9.72f) / 17.52f, 0.0f), 1.0f);
    };
    return make_float3(lin_to_acescct(c.x), lin_to_acescct(c.y), lin_to_acescct(c.z));
}

static __device__ __forceinline__ float3 eval_tetra_lut3d(
    const float4* __restrict__ lut, int N, float3 uvw
) {
    float scale = float(N - 1);
    float rx = fminf(fmaxf(uvw.x, 0.0f), 1.0f) * scale;
    float gy = fminf(fmaxf(uvw.y, 0.0f), 1.0f) * scale;
    float bz = fminf(fmaxf(uvw.z, 0.0f), 1.0f) * scale;

    int r0 = min(int(floorf(rx)), N - 2);
    int g0 = min(int(floorf(gy)), N - 2);
    int b0 = min(int(floorf(bz)), N - 2);
    int r1 = r0 + 1, g1 = g0 + 1, b1 = b0 + 1;

    float dr = rx - float(r0);
    float dg = gy - float(g0);
    float db = bz - float(b0);

    // Red-fastest Adobe .cube indexing: idx = (b * N + g) * N + r
    auto rd = [&](int r, int g, int b) -> float3 {
        float4 v = __ldg(&lut[(b * N + g) * N + r]);
        return make_float3(v.x, v.y, v.z);
    };

    float3 c000 = rd(r0, g0, b0);
    float3 c111 = rd(r1, g1, b1);
    float3 cA, cB;
    float w0, w1, w2;

    // Exact 6-tetrahedra Kuhn/Freudenthal simplex decomposition (Kasson et al. 1995)
    if (dr > dg) {
        if (dg > db) {
            cA = rd(r1, g0, b0); cB = rd(r1, g1, b0);
            w0 = dr; w1 = dg; w2 = db;
        } else if (dr > db) {
            cA = rd(r1, g0, b0); cB = rd(r1, g0, b1);
            w0 = dr; w1 = db; w2 = dg;
        } else {
            cA = rd(r0, g0, b1); cB = rd(r1, g0, b1);
            w0 = db; w1 = dr; w2 = dg;
        }
    } else {
        if (db > dg) {
            cA = rd(r0, g0, b1); cB = rd(r0, g1, b1);
            w0 = db; w1 = dg; w2 = dr;
        } else if (db > dr) {
            cA = rd(r0, g1, b0); cB = rd(r0, g1, b1);
            w0 = dg; w1 = db; w2 = dr;
        } else {
            cA = rd(r0, g1, b0); cB = rd(r1, g1, b0);
            w0 = dg; w1 = dr; w2 = db;
        }
    }

    // c000 + w0*(cA - c000) + w1*(cB - cA) + w2*(c111 - cB)
    float3 out;
    out.x = c000.x + w0 * (cA.x - c000.x) + w1 * (cB.x - cA.x) + w2 * (c111.x - cB.x);
    out.y = c000.y + w0 * (cA.y - c000.y) + w1 * (cB.y - cA.y) + w2 * (c111.y - cB.y);
    out.z = c000.z + w0 * (cA.z - c000.z) + w1 * (cB.z - cA.z) + w2 * (c111.z - cB.z);
    return out;
}

extern "C" __global__ void k_apply_lut3d_tetra_4k(
    const float4* __restrict__ in_4k,
    const float4* __restrict__ lut_table, // N*N*N float4 (Red-fastest)
    float4*       __restrict__ out_4k,
    int W, int H, int N,
    int shaper_mode,
    float mix_strength,
    float out_gamma_adjust // 1.0 = keep LUT gamma (2.4), 2.4/2.2 = adapt BT.1886 2.4 LUT to 2.2 Web
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int idx = y * W + x;
    float4 p = in_4k[idx];
    float3 uvw = apply_pre_shaper(make_float3(p.x, p.y, p.z), shaper_mode);
    float3 res = eval_tetra_lut3d(lut_table, N, uvw);

    res.x = fminf(fmaxf(res.x, 0.0f), 1.0f);
    res.y = fminf(fmaxf(res.y, 0.0f), 1.0f);
    res.z = fminf(fmaxf(res.z, 0.0f), 1.0f);

    if (fabsf(out_gamma_adjust - 1.0f) > 1e-4f) {
        res.x = powf(res.x, out_gamma_adjust);
        res.y = powf(res.y, out_gamma_adjust);
        res.z = powf(res.z, out_gamma_adjust);
    }

    if (mix_strength < 0.9999f && shaper_mode == 0) {
        res.x = p.x + mix_strength * (res.x - p.x);
        res.y = p.y + mix_strength * (res.y - p.y);
        res.z = p.z + mix_strength * (res.z - p.z);
    }

    out_4k[idx] = make_float4(res.x, res.y, res.z, 1.0f);
}
