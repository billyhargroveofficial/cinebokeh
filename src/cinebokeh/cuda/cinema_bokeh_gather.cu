// Pass 3: Half-Res (1920x1080) __shared__ Memory Exact Pixel-Grid RED Cinema Bokeh Gather
// Clean-room implementation grounded in Potmesil & Chakravarty ('81), Zeiss Nasse ('10),
// Abadie ('18), Wadhwa ('18), BokehMe ('22), Dr.Bokeh ('24).
#include "lens_params.cuh"

__constant__ LensParams c_lens;

__device__ __forceinline__ float smoothstepf(float e0, float e1, float x) {
    float t = fminf(fmaxf((x - e0) / (e1 - e0), 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Pass 3a-1: Max |CoC| * loca_max_scale per 16x16 tile (120x68 grid for 1920x1080)
extern "C" __global__ void tile_max_coc_reduce(
    const float4* __restrict__ bg_coc,
    float*        __restrict__ tile_max_r,
    int W, int H
) {
    __shared__ float s_max[256];
    int tx = threadIdx.x, ty = threadIdx.y;
    int tid = ty * 16 + tx;
    int gx = blockIdx.x * 16 + tx;
    int gy = blockIdx.y * 16 + ty;

    float v = 0.0f;
    if (gx < W && gy < H) {
        float k_max = fmaxf(fabsf(c_lens.loca_kappa_r),
                      fmaxf(fabsf(c_lens.loca_kappa_g), fabsf(c_lens.loca_kappa_b)));
        float mul = 1.0f + c_lens.loca_strength * k_max;
        v = fabsf(bg_coc[gy * W + gx].w) * mul;
    }
    s_max[tid] = v;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_max[tid] = fmaxf(s_max[tid], s_max[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        tile_max_r[blockIdx.y * gridDim.x + blockIdx.x] = s_max[0];
    }
}

// Pass 3a-2: Separable conservative tile halo dilation (horizontal)
extern "C" __global__ void tile_max_coc_dilate_h(
    const float* __restrict__ in_r,
    float*       __restrict__ tmp_r,
    int TW, int TH, int tile_rad
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= TW || y >= TH) return;
    float m = 0.0f;
    int x0 = max(0, x - tile_rad), x1 = min(TW - 1, x + tile_rad);
    for (int sx = x0; sx <= x1; ++sx) {
        m = fmaxf(m, in_r[y * TW + sx]);
    }
    tmp_r[y * TW + x] = m;
}

// Pass 3a-3: Separable conservative tile halo dilation (vertical)
extern "C" __global__ void tile_max_coc_dilate_v(
    const float* __restrict__ tmp_r,
    float*       __restrict__ out_r,
    int TW, int TH, int tile_rad
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= TW || y >= TH) return;
    float m = 0.0f;
    int y0 = max(0, y - tile_rad), y1 = min(TH - 1, y + tile_rad);
    for (int sy = y0; sy <= y1; ++sy) {
        m = fmaxf(m, tmp_r[sy * TW + x]);
    }
    out_r[y * TW + x] = m;
}

__device__ __forceinline__ float eval_channel_psf(
    float dx, float dy, float r_c, float r_sign,
    float rho, float ur_x, float ur_y, float ut_x, float ut_y
) {
    float R = fmaxf(fabsf(r_c), 0.5f);
    float ux = (dx * c_lens.anamorphic_squeeze) / R;
    float uy = dy / R;

    // Project onto source-anchored radial/tangential basis + bounded Petzval corner swirl
    float u_r = ux * ur_x + uy * ur_y;
    float u_t = ux * ut_x + uy * ut_y;
    float swirl_fac = c_lens.swirl_strength * rho * rho;
    float tr = u_r * (1.0f + swirl_fac);
    float tt = u_t / (1.0f + 0.5f * swirl_fac);

    float rp = hypotf(tr, tt);
    float aa = 0.75f / R;
    if (rp > 1.0f + aa) return 0.0f;

    // Curved N-blade iris with physical near/far 180-deg inversion
    float r_iris = 1.0f;
    if (rp > 1e-5f && c_lens.blade_roundness < 0.999f) {
        float phi = atan2f(tt, tr) - c_lens.blade_rotation_rad
                  - (r_sign < 0.0f ? 3.14159265f : 0.0f);
        float sector = 6.28318531f / float(c_lens.blade_count);
        float half_sec = 0.5f * sector;
        float mod_phi = phi - sector * floorf(phi / sector) - half_sec;
        float r_poly = cosf(half_sec) / fmaxf(cosf(mod_phi), 1e-4f);
        r_iris = (1.0f - c_lens.blade_roundness) * r_poly + c_lens.blade_roundness;
    }
    float m_iris = 1.0f - smoothstepf(r_iris - aa, r_iris + aa, rp);
    if (m_iris <= 0.0f) return 0.0f;

    // Two-circle cat's-eye optical vignetting toward frame corners
    float m_cat = 1.0f;
    if (c_lens.catseye_strength > 1e-4f && rho > c_lens.catseye_clear_radius) {
        float d_vig = c_lens.catseye_strength
                    * powf(rho - c_lens.catseye_clear_radius, c_lens.catseye_gamma);
        float rb = c_lens.catseye_barrel_radius;
        float rc_p = hypotf(tr - d_vig, tt);
        float rc_m = hypotf(tr + c_lens.catseye_rear_balance * d_vig, tt);
        m_cat = (1.0f - smoothstepf(rb - aa, rb + aa, rc_p))
              * (1.0f - smoothstepf(rb - aa, rb + aa, rc_m));
        if (m_cat <= 0.0f) return 0.0f;
    }

    // Overcorrected Spherical Aberration bright rim (with small-CoC fade & midpoint edge clamp)
    float r_norm = fminf(rp / fmaxf(r_iris, 1e-4f), fmaxf(0.0f, 1.0f - 0.5f / R));
    float sa_fade = smoothstepf(2.5f, 8.0f, 2.0f * R);
    float s_eff = c_lens.sa_strength * r_sign * sa_fade;
    float t_sa = 1.0f;
    if (s_eff > 1e-4f) {
        float r2 = r_norm * r_norm;
        float r6 = r2 * r2 * r2;
        float dr = (r_norm - c_lens.sa_rim_radius) / fmaxf(c_lens.sa_rim_sigma, 0.01f);
        t_sa = (1.0f - 0.35f * s_eff)
             + s_eff * (0.40f * r6 + 0.60f * expf(-0.5f * dr * dr));
    } else if (s_eff < -1e-4f) {
        t_sa = expf(-2.2f * fabsf(s_eff) * r_norm * r_norm);
    }

    // Subtle aspheric SPDT onion-ring micro-modulation
    float t_onion = 1.0f
                  + c_lens.onion_strength * (r_norm * r_norm)
                  * cosf(6.28318531f * c_lens.onion_freq * r_norm);

    return (m_iris * m_cat * t_sa * t_onion) / (3.14159265f * R * R + 0.25f);
}

template<int HALO>
__device__ void cinema_bokeh_gather_impl(
    const float4* __restrict__ bg_in,
    const float*  __restrict__ tile_max_r,
    float4*       __restrict__ bg_out
) {
    extern __shared__ uint2 smem_tile[]; // half4 packed as uint2 (8 B/texel)
    constexpr int TILE = 16;
    constexpr int SPAN = TILE + 2 * HALO;

    const int bx = blockIdx.x, by = blockIdx.y;
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int gx = bx * TILE + tx;
    const int gy = by * TILE + ty;
    const int W = c_lens.w_half, H = c_lens.h_half;

    const float max_r = tile_max_r[by * gridDim.x + bx];
    if (c_lens.bypass_bokeh || max_r < 0.35f) {
        if (gx < W && gy < H) bg_out[gy * W + gx] = bg_in[gy * W + gx];
        return;
    }

    // Cooperative coalesced tile+halo load into half4 shared memory
    const int tid = ty * TILE + tx;
    const int base_x = bx * TILE - HALO;
    const int base_y = by * TILE - HALO;
    for (int idx = tid; idx < SPAN * SPAN; idx += TILE * TILE) {
        int ly = idx / SPAN;
        int lx = idx - ly * SPAN;
        int sx = min(max(base_x + lx, 0), W - 1);
        int sy = min(max(base_y + ly, 0), H - 1);
        float4 v = bg_in[sy * W + sx];
        smem_tile[idx] = pack_half4(v.x, v.y, v.z, v.w);
    }
    __syncthreads();
    if (gx >= W || gy >= H) return;

    const int rad = min(int(ceilf(max_r)) + 1, HALO);
    const float4 center = bg_in[gy * W + gx];
    const float abs_rx = fabsf(center.w);

    float acc_r = 0.0f, acc_g = 0.0f, acc_b = 0.0f;
    float w_r   = 0.0f, w_g   = 0.0f, w_b   = 0.0f;

    const float loca_s = c_lens.loca_strength;
    const float k_max = fmaxf(fabsf(c_lens.loca_kappa_r),
                        fmaxf(fabsf(c_lens.loca_kappa_g), fabsf(c_lens.loca_kappa_b)));
    const float loca_max_mul = 1.0f + loca_s * k_max;

    for (int dy = -rad; dy <= rad; ++dy) {
        const int row_off = (ty + HALO + dy) * SPAN + (tx + HALO);
        const int sy = gy + dy;
        const float dyf = float(dy);
        const int max_dx = int(floorf(sqrtf(fmaxf(0.0f, float(rad * rad - dy * dy)))));
        for (int dx = -max_dx; dx <= max_dx; ++dx) {
            float4 sv = unpack_half4(smem_tile[row_off + dx]);
            const float ry = sv.w;
            const float abs_ry = fabsf(ry);
            const float dxf = float(dx);
            const float dist2 = dxf * dxf + dyf * dyf;
            const float bound = abs_ry * loca_max_mul + 1.0f;
            if (dist2 > bound * bound) continue;

            // Source-anchored radial/tangential field basis (eliminates center pinwheel seam)
            float qx = (float(gx + dx) - c_lens.cx_half) * c_lens.inv_half_diag;
            float qy = (float(sy)      - c_lens.cy_half) * c_lens.inv_half_diag;
            float rho = hypotf(qx, qy);
            float ur_x = (rho > 1e-5f) ? (qx / rho) : 1.0f;
            float ur_y = (rho > 1e-5f) ? (qy / rho) : 0.0f;
            float ut_x = -ur_y, ut_y = ur_x;

            // C1-continuous BG-internal depth occlusion gate
            float dist = sqrtf(dist2);
            float behind = smoothstepf(0.05f * abs_ry, 0.25f * abs_ry, abs_ry - abs_rx);
            float occ = (1.0f - behind)
                      + behind * smoothstepf(1.15f * abs_rx + 0.5f, 0.75f * abs_rx, dist);
            if (occ <= 1e-5f) continue;

            const float r_sign = (ry >= 0.0f) ? 1.0f : -1.0f;
            const float rR = ry * (1.0f + r_sign * loca_s * c_lens.loca_kappa_r);
            const float rG = ry * (1.0f + r_sign * loca_s * c_lens.loca_kappa_g);
            const float rB = ry * (1.0f + r_sign * loca_s * c_lens.loca_kappa_b);

            float kR = occ * eval_channel_psf(dxf, dyf, rR, r_sign, rho, ur_x, ur_y, ut_x, ut_y);
            float kG = (loca_s > 1e-4f)
                     ? occ * eval_channel_psf(dxf, dyf, rG, r_sign, rho, ur_x, ur_y, ut_x, ut_y)
                     : kR;
            float kB = (loca_s > 1e-4f)
                     ? occ * eval_channel_psf(dxf, dyf, rB, r_sign, rho, ur_x, ur_y, ut_x, ut_y)
                     : kR;

            acc_r += sv.x * kR; w_r += kR;
            acc_g += sv.y * kG; w_g += kG;
            acc_b += sv.z * kB; w_b += kB;
        }
    }

    // Per-channel normalization guarantees 0.000 flat-wall LoCA color cast
    float out_r = (w_r > 1e-7f) ? (acc_r / w_r) : center.x;
    float out_g = (w_g > 1e-7f) ? (acc_g / w_g) : center.y;
    float out_b = (w_b > 1e-7f) ? (acc_b / w_b) : center.z;
    bg_out[gy * W + gx] = make_float4(out_r, out_g, out_b, center.w);
}

extern "C" __global__ void cinema_bokeh_gather_h24(
    const float4* bg_in, const float* tile_max_r, float4* bg_out
) {
    cinema_bokeh_gather_impl<24>(bg_in, tile_max_r, bg_out);
}

extern "C" __global__ void cinema_bokeh_gather_h36(
    const float4* bg_in, const float* tile_max_r, float4* bg_out
) {
    cinema_bokeh_gather_impl<36>(bg_in, tile_max_r, bg_out);
}
