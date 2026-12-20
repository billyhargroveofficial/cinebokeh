// Pass 4a: Clamped 16-Tap Catmull-Rom 4K Upsample + Radial Lateral CA (LaCA)
// + CoC-Proportional PCG32 Sensor Grain + Linear OVER Composite with 4K Unmixed Foreground.
#include "lens_params.cuh"

__constant__ LensParams c_lens;

static __device__ __forceinline__ uint32_t pcg32_next(uint32_t v) {
    uint32_t state = v * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

static __device__ __forceinline__ float gaussian_noise(int x, int y, uint32_t frame, uint32_t ch) {
    uint32_t s1 = uint32_t(x) * 374761393u + uint32_t(y) * 668265263u + frame * 1274126177u + ch * 2246822519u;
    float u1 = fmaxf(float(pcg32_next(s1) & 0x00FFFFFFu) * (1.0f / 16777216.0f), 1e-6f);
    float u2 = float(pcg32_next(s1 ^ 0x9E3779B9u) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318531f * u2);
}

static __device__ __forceinline__ void catmull_rom_weights(float t, float w[4]) {
    float t2 = t * t;
    float t3 = t2 * t;
    w[0] = -0.5f * t + t2 - 0.5f * t3;
    w[1] =  1.0f - 2.5f * t2 + 1.5f * t3;
    w[2] =  0.5f * t + 2.0f * t2 - 1.5f * t3;
    w[3] = -0.5f * t2 + 0.5f * t3;
}

// Clamped 16-tap Catmull-Rom sample for a single channel (0=R, 1=G, 2=B, 3=CoC)
// Clamped to nearest 2x2 neighborhood [min, max] -> zero HDR negative ringing halos!
static __device__ __forceinline__ float sample_clamped_catmull_rom(
    const float4* __restrict__ tex,
    int W, int H,
    float fx, float fy,
    int ch
) {
    fx = fminf(fmaxf(fx, 0.0f), float(W - 1));
    fy = fminf(fmaxf(fy, 0.0f), float(H - 1));
    int ix = int(floorf(fx));
    int iy = int(floorf(fy));
    float tx = fx - float(ix);
    float ty = fy - float(iy);

    float wx[4], wy[4];
    catmull_rom_weights(tx, wx);
    catmull_rom_weights(ty, wy);

    auto fetch = [&](int sx, int sy) -> float {
        sx = min(max(sx, 0), W - 1);
        sy = min(max(sy, 0), H - 1);
        float4 v = tex[sy * W + sx];
        if (ch == 0) return v.x;
        if (ch == 1) return v.y;
        if (ch == 2) return v.z;
        return v.w;
    };

    float sum = 0.0f;
    float lo = 1e30f, hi = -1e30f;
    for (int j = 0; j < 4; ++j) {
        int sy = iy + j - 1;
        float row_sum = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int sx = ix + i - 1;
            float val = fetch(sx, sy);
            row_sum += wx[i] * val;
            if ((i == 1 || i == 2) && (j == 1 || j == 2)) {
                lo = fminf(lo, val);
                hi = fmaxf(hi, val);
            }
        }
        sum += wy[j] * row_sum;
    }
    return fminf(fmaxf(sum, lo), hi);
}

extern "C" __global__ void composite_upsample_laca_4k(
    const float4* __restrict__ bg_bokeh_1080,  // (R, G, B, coc_half)
    const float4* __restrict__ f_unmixed_4k,   // (F_r, F_g, F_b, alpha)
    const float4* __restrict__ orig_lin_4k,    // for exact bypass_bokeh identity mode
    float4*       __restrict__ out_lin_4k,     // (R, G, B, 1.0)
    float*        __restrict__ out_blur_w_4k   // [0..1] for chroma AA in Pass 4b
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int W = c_lens.w_full, H = c_lens.h_full;
    if (x >= W || y >= H) return;

    int idx = y * W + x;
    if (c_lens.bypass_bokeh) {
        out_lin_4k[idx] = orig_lin_4k[idx];
        if (out_blur_w_4k != nullptr) out_blur_w_4k[idx] = 0.0f;
        return;
    }

    int Wh = c_lens.w_half, Hh = c_lens.h_half;
    float hx = (float(x) + 0.5f) * 0.5f - 0.5f;
    float hy = (float(y) + 0.5f) * 0.5f - 0.5f;

    // Radial Lateral Chromatic Aberration (LaCA) toward frame corners
    float dx_laca = 0.0f, dy_laca = 0.0f;
    if (c_lens.laca_strength > 1e-4f) {
        float cx4 = 0.5f * float(W);
        float cy4 = 0.5f * float(H);
        float inv_diag4 = 1.0f / (0.5f * hypotf(float(W), float(H)));
        float qx = (float(x) - cx4) * inv_diag4;
        float qy = (float(y) - cy4) * inv_diag4;
        float rho = hypotf(qx, qy);
        if (rho > 1e-5f) {
            float shift_half = 0.5f * c_lens.laca_strength * c_lens.laca_max_shift_4k_px
                             * powf(rho, c_lens.laca_gamma);
            dx_laca = shift_half * (qx / rho);
            dy_laca = shift_half * (qy / rho);
        }
    }

    float bg_r = sample_clamped_catmull_rom(bg_bokeh_1080, Wh, Hh, hx + dx_laca, hy + dy_laca, 0);
    float bg_g = sample_clamped_catmull_rom(bg_bokeh_1080, Wh, Hh, hx,           hy,           1);
    float bg_b = sample_clamped_catmull_rom(bg_bokeh_1080, Wh, Hh, hx - dx_laca, hy - dy_laca, 2);
    float coc_bg = fabsf(sample_clamped_catmull_rom(bg_bokeh_1080, Wh, Hh, hx, hy, 3));

    // CoC-proportional linear sensor grain restoration (Wadhwa SIGGRAPH 2018)
    if (c_lens.grain_amount > 1e-6f && coc_bg > 0.25f) {
        float g_fac = c_lens.grain_amount * fminf(1.0f, coc_bg * 0.25f);
        float lum = fmaxf(0.2126f * bg_r + 0.7152f * bg_g + 0.0722f * bg_b, 0.04f);
        float shot = g_fac * sqrtf(lum);
        // Slightly correlated luma+chroma sensor noise for organic look
        float n_luma = gaussian_noise(x, y, c_lens.frame_index, 0u);
        float n_r = 0.75f * n_luma + 0.25f * gaussian_noise(x, y, c_lens.frame_index, 1u);
        float n_g = 0.75f * n_luma + 0.25f * gaussian_noise(x, y, c_lens.frame_index, 2u);
        float n_b = 0.75f * n_luma + 0.25f * gaussian_noise(x, y, c_lens.frame_index, 3u);
        constexpr float R0 = -0.05641088f;
        bg_r = fmaxf(bg_r + shot * n_r, R0);
        bg_g = fmaxf(bg_g + shot * n_g, R0);
        bg_b = fmaxf(bg_b + shot * n_b, R0);
    }

    // Linear OVER composite with razor-sharp unmixed 4K foreground
    float4 fg = f_unmixed_4k[idx];
    float a = fminf(fmaxf(fg.w, 0.0f), 1.0f);
    float oma = 1.0f - a;

    float out_r = a * fg.x + oma * bg_r;
    float out_g = a * fg.y + oma * bg_g;
    float out_b = a * fg.z + oma * bg_b;

    out_lin_4k[idx] = make_float4(out_r, out_g, out_b, 1.0f);
    if (out_blur_w_4k != nullptr) {
        out_blur_w_4k[idx] = oma * fminf(1.0f, coc_bg * 0.25f);
    }
}
