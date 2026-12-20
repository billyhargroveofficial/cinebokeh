// Pass 2: Ironclad 0.00% FG/BG separation, Dual-Mode Disocclusion Fill
// (Tripod Clean-Plate OR Single-Frame Multi-Scale Pull-Push),
// Germer (ICPR 2020) Hair Color Unmixing, and 1080p CoC + Soft HDR Pop packing.
#include "lens_params.cuh"

__constant__ LensParams c_lens;

// 2a-1: Threshold alpha -> M0 + horizontal morphological dilation
extern "C" __global__ void guard_dilate_h(
    const float* __restrict__ alpha_4k,
    uint8_t*     __restrict__ m_tmp,
    int W, int H, int radius, float alpha_thresh
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    uint8_t hit = 0;
    int x0 = max(0, x - radius);
    int x1 = min(W - 1, x + radius);
    int row = y * W;
    for (int sx = x0; sx <= x1; ++sx) {
        if (alpha_4k[row + sx] > alpha_thresh) {
            hit = 1;
            break;
        }
    }
    m_tmp[row + x] = hit;
}

// 2a-2: Vertical morphological dilation -> M_occ (1 = strictly excluded from live BG)
extern "C" __global__ void guard_dilate_v(
    const uint8_t* __restrict__ m_tmp,
    uint8_t*       __restrict__ m_occ,
    int W, int H, int radius
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    uint8_t hit = 0;
    int y0 = max(0, y - radius);
    int y1 = min(H - 1, y + radius);
    for (int sy = y0; sy <= y1; ++sy) {
        if (m_tmp[sy * W + x] != 0) {
            hit = 1;
            break;
        }
    }
    m_occ[y * W + x] = hit;
}

// 2b-init: Downsample valid-only 4K background (M_occ == 0) + depth into 1080p pull-push base
// Uses centroid-preserving [1, 3, 3, 1]/8 tent weights ONLY over valid pixels (M_occ == 0).
extern "C" __global__ void init_bg_valid_half(
    const float4*  __restrict__ i_lin_4k,
    const uint8_t* __restrict__ m_occ_4k,
    const float*   __restrict__ inv_depth_4k, // 1/m (0.0 = inf)
    float4*        __restrict__ bg_rgbw_1080, // (R, G, B, valid_weight)
    float2*        __restrict__ bg_zw_1080,   // (inv_depth_m, valid_weight)
    int W_full, int H_full, int W_half, int H_half
) {
    int hx = blockIdx.x * blockDim.x + threadIdx.x;
    int hy = blockIdx.y * blockDim.y + threadIdx.y;
    if (hx >= W_half || hy >= H_half) return;

    static constexpr float k4[4] = {0.125f, 0.375f, 0.375f, 0.125f};
    int bx = hx * 2 - 1;
    int by = hy * 2 - 1;

    float acc_r = 0.0f, acc_g = 0.0f, acc_b = 0.0f, acc_z = 0.0f, w_sum = 0.0f;
    for (int j = 0; j < 4; ++j) {
        int sy = min(max(by + j, 0), H_full - 1);
        float wy = k4[j];
        for (int i = 0; i < 4; ++i) {
            int sx = min(max(bx + i, 0), W_full - 1);
            int idx4 = sy * W_full + sx;
            if (m_occ_4k[idx4] == 0) {
                float w = wy * k4[i];
                float4 c = i_lin_4k[idx4];
                acc_r += c.x * w;
                acc_g += c.y * w;
                acc_b += c.z * w;
                acc_z += inv_depth_4k[idx4] * w;
                w_sum += w;
            }
        }
    }

    int out_idx = hy * W_half + hx;
    if (w_sum > 1e-6f) {
        float inv_w = 1.0f / w_sum;
        bg_rgbw_1080[out_idx] = make_float4(acc_r * inv_w, acc_g * inv_w, acc_b * inv_w, 1.0f);
        bg_zw_1080[out_idx]   = make_float2(acc_z * inv_w, 1.0f);
    } else {
        bg_rgbw_1080[out_idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        bg_zw_1080[out_idx]   = make_float2(0.0f, 0.0f);
    }
}

// Mode B Pull (Analysis): [1, 3, 3, 1]/8 valid-weighted downsample of RGBW and ZW
extern "C" __global__ void pull_push_down(
    const float4* __restrict__ src_rgbw,
    const float2* __restrict__ src_zw,
    float4*       __restrict__ dst_rgbw,
    float2*       __restrict__ dst_zw,
    int W_src, int H_src, int W_dst, int H_dst
) {
    int dx = blockIdx.x * blockDim.x + threadIdx.x;
    int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= W_dst || dy >= H_dst) return;

    static constexpr float k4[4] = {0.125f, 0.375f, 0.375f, 0.125f};
    int bx = dx * 2 - 1;
    int by = dy * 2 - 1;

    float acc_r = 0.0f, acc_g = 0.0f, acc_b = 0.0f, acc_z = 0.0f;
    float w_sum = 0.0f;
    for (int j = 0; j < 4; ++j) {
        int sy = min(max(by + j, 0), H_src - 1);
        float wy = k4[j];
        for (int i = 0; i < 4; ++i) {
            int sx = min(max(bx + i, 0), W_src - 1);
            int sidx = sy * W_src + sx;
            float4 c = src_rgbw[sidx];
            if (c.w > 1e-6f) {
                float w = wy * k4[i] * c.w;
                acc_r += c.x * w;
                acc_g += c.y * w;
                acc_b += c.z * w;
                acc_z += src_zw[sidx].x * w;
                w_sum += w;
            }
        }
    }

    int didx = dy * W_dst + dx;
    if (w_sum > 1e-6f) {
        float inv_w = 1.0f / w_sum;
        float v_out = fminf(1.0f, w_sum);
        dst_rgbw[didx] = make_float4(acc_r * inv_w, acc_g * inv_w, acc_b * inv_w, v_out);
        dst_zw[didx]   = make_float2(acc_z * inv_w, v_out);
    } else {
        dst_rgbw[didx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        dst_zw[didx]   = make_float2(0.0f, 0.0f);
    }
}

// Mode B Push (Synthesis): bilinear tent upsample coarse level behind invalid fine texels
extern "C" __global__ void pull_push_up(
    const float4* __restrict__ coarse_rgbw,
    const float2* __restrict__ coarse_zw,
    float4*       __restrict__ fine_rgbw,
    float2*       __restrict__ fine_zw,
    int W_coarse, int H_coarse, int W_fine, int H_fine
) {
    int fx = blockIdx.x * blockDim.x + threadIdx.x;
    int fy = blockIdx.y * blockDim.y + threadIdx.y;
    if (fx >= W_fine || fy >= H_fine) return;

    int fidx = fy * W_fine + fx;
    float4 f_c = fine_rgbw[fidx];
    if (f_c.w >= 0.9999f) return;

    float cx = ((float(fx) + 0.5f) * float(W_coarse) / float(W_fine)) - 0.5f;
    float cy = ((float(fy) + 0.5f) * float(H_coarse) / float(H_fine)) - 0.5f;
    int x0 = min(max(int(floorf(cx)), 0), W_coarse - 1);
    int y0 = min(max(int(floorf(cy)), 0), H_coarse - 1);
    int x1 = min(x0 + 1, W_coarse - 1);
    int y1 = min(y0 + 1, H_coarse - 1);
    float tx = fminf(fmaxf(cx - float(x0), 0.0f), 1.0f);
    float ty = fminf(fmaxf(cy - float(y0), 0.0f), 1.0f);

    float w00 = (1.0f - tx) * (1.0f - ty);
    float w10 = tx * (1.0f - ty);
    float w01 = (1.0f - tx) * ty;
    float w11 = tx * ty;

    int i00 = y0 * W_coarse + x0, i10 = y0 * W_coarse + x1;
    int i01 = y1 * W_coarse + x0, i11 = y1 * W_coarse + x1;
    float4 c00 = coarse_rgbw[i00], c10 = coarse_rgbw[i10], c01 = coarse_rgbw[i01], c11 = coarse_rgbw[i11];
    float2 z00 = coarse_zw[i00],   z10 = coarse_zw[i10],   z01 = coarse_zw[i01],   z11 = coarse_zw[i11];

    float ws = w00 * c00.w + w10 * c10.w + w01 * c01.w + w11 * c11.w;
    if (ws > 1e-6f) {
        float inv_ws = 1.0f / ws;
        float ur = (w00 * c00.w * c00.x + w10 * c10.w * c10.x + w01 * c01.w * c01.x + w11 * c11.w * c11.x) * inv_ws;
        float ug = (w00 * c00.w * c00.y + w10 * c10.w * c10.y + w01 * c01.w * c01.y + w11 * c11.w * c11.y) * inv_ws;
        float ub = (w00 * c00.w * c00.z + w10 * c10.w * c10.z + w01 * c01.w * c01.z + w11 * c11.w * c11.z) * inv_ws;
        float uz = (w00 * c00.w * z00.x + w10 * c10.w * z10.x + w01 * c01.w * z01.x + w11 * c11.w * z11.x) * inv_ws;

        float v = f_c.w;
        float2 f_z = fine_zw[fidx];
        fine_rgbw[fidx] = make_float4(v * f_c.x + (1.0f - v) * ur,
                                      v * f_c.y + (1.0f - v) * ug,
                                      v * f_c.z + (1.0f - v) * ub,
                                      1.0f);
        fine_zw[fidx] = make_float2(v * f_z.x + (1.0f - v) * uz, 1.0f);
    }
}

// Mode A (Tripod Clean-Plate): Blend live unoccluded pixels with gain-matched static clean plate.
// Inside M_occ == 1, blend weight is strictly 1.0 (0.00% live foreground contribution).
extern "C" __global__ void apply_tripod_cleanplate_half(
    const float4*  __restrict__ live_rgbw_1080,  // live valid-only from init_bg_valid_half
    const float2*  __restrict__ live_zw_1080,
    const float4*  __restrict__ clean_rgb_1080,  // static clean plate (Linear AppleWG, w=inv_depth_bg)
    const float3*  __restrict__ gain_rgb_1080,   // optional nullptr -> gain 1.0
    float4*        __restrict__ out_rgbw_1080,
    float2*        __restrict__ out_zw_1080,
    int W_half, int H_half
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W_half || y >= H_half) return;

    int idx = y * W_half + x;
    float4 live = live_rgbw_1080[idx];
    float4 cp   = clean_rgb_1080[idx];
    if (live.w >= 0.9999f) {
        out_rgbw_1080[idx] = live;
        out_zw_1080[idx]   = make_float2(cp.w > 0.0f ? cp.w : live_zw_1080[idx].x, 1.0f);
    } else {
        float gr = 1.0f, gg = 1.0f, gb = 1.0f;
        if (gain_rgb_1080 != nullptr) {
            float3 g = gain_rgb_1080[idx];
            gr = g.x; gg = g.y; gb = g.z;
        }
        out_rgbw_1080[idx] = make_float4(cp.x * gr, cp.y * gg, cp.z * gb, 1.0f);
        out_zw_1080[idx]   = make_float2(cp.w, 1.0f);
    }
}

// 2c-1: Separable opaque foreground color extension (alpha > 0.96) for hair color unmixing
extern "C" __global__ void fg_color_extend_h(
    const float4* __restrict__ i_lin_4k,
    const float*  __restrict__ alpha_4k,
    float4*       __restrict__ fg_ext_tmp,
    int W, int H, int radius
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int idx = y * W + x;
    float a_c = alpha_4k[idx];
    if (a_c > 0.97f) {
        float4 c = i_lin_4k[idx];
        fg_ext_tmp[idx] = make_float4(c.x, c.y, c.z, 1.0f);
        return;
    }
    if (a_c <= 0.002f) {
        fg_ext_tmp[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float ar = 0.0f, ag = 0.0f, ab = 0.0f, ws = 0.0f;
    int x0 = max(0, x - radius), x1 = min(W - 1, x + radius);
    int row = y * W;
    for (int sx = x0; sx <= x1; ++sx) {
        float sa = alpha_4k[row + sx];
        if (sa > 0.95f) {
            float w = 1.0f / (1.0f + fabsf(float(sx - x)));
            float4 c = i_lin_4k[row + sx];
            ar += c.x * w; ag += c.y * w; ab += c.z * w; ws += w;
        }
    }
    if (ws > 1e-6f) {
        fg_ext_tmp[idx] = make_float4(ar / ws, ag / ws, ab / ws, 1.0f);
    } else {
        float4 c = i_lin_4k[idx];
        fg_ext_tmp[idx] = make_float4(c.x, c.y, c.z, 0.0f);
    }
}

// 2c-2: Vertical extension + Germer (ICPR 2020) regularized hair color unmixing on 0.005 < alpha < 0.995
extern "C" __global__ void fg_hair_unmix_4k(
    const float4* __restrict__ i_lin_4k,
    const float*  __restrict__ alpha_4k,
    const float4* __restrict__ fg_ext_tmp,
    const float4* __restrict__ bg_filled_1080, // reconstructed BG (R,G,B,w)
    float4*       __restrict__ f_unmixed_4k,   // output (F_r, F_g, F_b, alpha)
    int W_full, int H_full, int W_half, int H_half, int radius
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W_full || y >= H_full) return;

    int idx = y * W_full + x;
    float a = fminf(fmaxf(alpha_4k[idx], 0.0f), 1.0f);
    float4 obs = i_lin_4k[idx];

    if (a >= 0.995f || a <= 0.005f) {
        f_unmixed_4k[idx] = make_float4(obs.x, obs.y, obs.z, a);
        return;
    }

    // Complete vertical FG interior extension
    float fr = 0.0f, fg = 0.0f, fb = 0.0f, ws = 0.0f;
    int y0 = max(0, y - radius), y1 = min(H_full - 1, y + radius);
    for (int sy = y0; sy <= y1; ++sy) {
        float4 e = fg_ext_tmp[sy * W_full + x];
        if (e.w > 0.5f) {
            float w = 1.0f / (1.0f + fabsf(float(sy - y)));
            fr += e.x * w; fg += e.y * w; fb += e.z * w; ws += w;
        }
    }
    float fbar_r = (ws > 1e-6f) ? (fr / ws) : obs.x;
    float fbar_g = (ws > 1e-6f) ? (fg / ws) : obs.y;
    float fbar_b = (ws > 1e-6f) ? (fb / ws) : obs.z;

    // Bilinear sample reconstructed local background B_est from 1080p
    float hx = ((float(x) + 0.5f) * 0.5f) - 0.5f;
    float hy = ((float(y) + 0.5f) * 0.5f) - 0.5f;
    int hx0 = min(max(int(floorf(hx)), 0), W_half - 1);
    int hy0 = min(max(int(floorf(hy)), 0), H_half - 1);
    int hx1 = min(hx0 + 1, W_half - 1);
    int hy1 = min(hy0 + 1, H_half - 1);
    float tx = fminf(fmaxf(hx - float(hx0), 0.0f), 1.0f);
    float ty = fminf(fmaxf(hy - float(hy0), 0.0f), 1.0f);

    float4 b00 = bg_filled_1080[hy0 * W_half + hx0];
    float4 b10 = bg_filled_1080[hy0 * W_half + hx1];
    float4 b01 = bg_filled_1080[hy1 * W_half + hx0];
    float4 b11 = bg_filled_1080[hy1 * W_half + hx1];
    auto bl = [&](float a00, float a10, float a01, float a11) {
        return (a00 + (a10 - a00) * tx) * (1.0f - ty) + (a01 + (a11 - a01) * tx) * ty;
    };
    float br = bl(b00.x, b10.x, b01.x, b11.x);
    float bg = bl(b00.y, b10.y, b01.y, b11.y);
    float bb = bl(b00.z, b10.z, b01.z, b11.z);

    // Regularized closed-form unmixing (Germer ICPR 2020)
    float lam = c_lens.fg_unmix_lambda;
    float inv_den = 1.0f / (a * a + lam);
    float oma = 1.0f - a;
    constexpr float R0 = -0.05641088f;
    float out_r = fminf(fmaxf((a * (obs.x - oma * br) + lam * fbar_r) * inv_den, R0), 20.0f);
    float out_g = fminf(fmaxf((a * (obs.y - oma * bg) + lam * fbar_g) * inv_den, R0), 20.0f);
    float out_b = fminf(fmaxf((a * (obs.z - oma * bb) + lam * fbar_b) * inv_den, R0), 20.0f);

    f_unmixed_4k[idx] = make_float4(out_r, out_g, out_b, a);
}

// 2d: Pack 1080p disoccluded background + signed physical CoC + optional soft HDR highlight pop
extern "C" __global__ void pack_bg_coc_and_hdr_pop(
    const float4* __restrict__ bg_rgbw_1080,
    const float2* __restrict__ bg_zw_1080,  // x = inv_depth_m (1/m)
    float4*       __restrict__ bg_coc_1080, // out: (R', G', B', coc_half_signed)
    int W_half, int H_half
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W_half || y >= H_half) return;

    int idx = y * W_half + x;
    float4 c = bg_rgbw_1080[idx];
    float inv_z = fmaxf(bg_zw_1080[idx].x, 0.0f); // 1/meters

    // Signed thin-lens CoC with focus dead-zone (Potmesil & Chakravarty 1981 + Wadhwa 2018)
    float inv_zf = 1.0f / fmaxf(c_lens.focus_dist_m, 0.1f);
    float d_diopt = inv_zf - inv_z; // >0 behind focus (far BG), <0 in front (near)
    float abs_dd = fabsf(d_diopt);
    float dd_eff = (abs_dd > c_lens.deadzone_diopters)
                 ? copysignf(abs_dd - c_lens.deadzone_diopters, d_diopt)
                 : 0.0f;

    float f_m  = c_lens.focal_length_mm * 0.001f;
    float ws_m = c_lens.sensor_width_mm * 0.001f;
    float denom = fmaxf(c_lens.f_stop * (c_lens.focus_dist_m - f_m), 1e-5f);
    float coc_scale = (float(W_half) / (2.0f * ws_m)) * (f_m * f_m / denom) * c_lens.focus_dist_m;
    float coc = fminf(fmaxf(coc_scale * dd_eff, -c_lens.max_coc_half_px), c_lens.max_coc_half_px);
    if (c_lens.bypass_bokeh) coc = 0.0f;

    float r = c.x, g = c.y, b = c.z;
    // Soft linear HDR highlight pop (for bright practical lights / fairy lights)
    if (c_lens.hdr_pop_gain > 1e-5f && fabsf(coc) > 1.5f) {
        float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        float excess = fmaxf(0.0f, lum - c_lens.hdr_pop_threshold);
        if (excess > 0.0f) {
            float boost = 1.0f + c_lens.hdr_pop_gain * (excess * excess) / (lum * (lum + 0.5f) + 1e-5f);
            r *= boost;
            g *= boost;
            b *= boost;
        }
    }

    bg_coc_1080[idx] = make_float4(r, g, b, coc);
}
