// Zero-header NVRTC CUDA C++ 4K Temporal Denoiser: VST-MC-TNLM+VC
// Clean-room MIT implementation grounded in:
//   - Hasinoff et al. (SIGGRAPH Asia 2016, HDR+ pairwise merge -> zero IIR comet tails)
//   - Kroeger et al. (ECCV 2016, DIS inverse-compositional optical flow)
//   - Schied et al. (HPG 2017/2018, SVGF/A-SVGF edge-avoiding a-trous polish)
//   - Salvi (GDC 2016) & Karis (SIGGRAPH 2014) YCoCg ray-clipped variance clamping
#include "lens_params.cuh"

// 1. Ingress: Linear AppleWG float4 -> Root-VST YCoCg FP16 (ushort4) + L1 1920x1080 luma
extern "C" __global__ void k_ingress_vst_ycocg(
    const float4* __restrict__ in_lin_4k,
    uint2*        __restrict__ out_ycocg_fp16, // packed half4: (Y, Co, Cg, 0)
    uint16_t*     __restrict__ out_l1_y_fp16,  // (H/2, W/2) FP16 luma
    int W, int H, float beta_n
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    float4 rgb = in_lin_4k[y * W + x];
    float sb = sqrtf(fmaxf(beta_n, 1e-6f));
    float ur = 2.0f * (sqrtf(fmaxf(rgb.x + beta_n, 0.0f)) - sb);
    float ug = 2.0f * (sqrtf(fmaxf(rgb.y + beta_n, 0.0f)) - sb);
    float ub = 2.0f * (sqrtf(fmaxf(rgb.z + beta_n, 0.0f)) - sb);

    // Exact reversible YCoCg
    float Co = ur - ub;
    float t1 = ub + 0.5f * Co;
    float Cg = ug - t1;
    float Y  = t1 + 0.5f * Cg;

    out_ycocg_fp16[y * W + x] = pack_half4(Y, Co, Cg, 0.0f);

    // 2x2 quad average for L1 luma pyramid (even threads write)
    if ((x & 1) == 0 && (y & 1) == 0) {
        int x1 = min(x + 1, W - 1);
        int y1 = min(y + 1, H - 1);
        auto get_y = [&](int sx, int sy) -> float {
            float4 c = in_lin_4k[sy * W + sx];
            float r = 2.0f * (sqrtf(fmaxf(c.x + beta_n, 0.0f)) - sb);
            float g = 2.0f * (sqrtf(fmaxf(c.y + beta_n, 0.0f)) - sb);
            float b = 2.0f * (sqrtf(fmaxf(c.z + beta_n, 0.0f)) - sb);
            return 0.25f * r + 0.5f * g + 0.25f * b;
        };
        float y_avg = 0.25f * (Y + get_y(x1, y) + get_y(x, y1) + get_y(x1, y1));
        out_l1_y_fp16[(y >> 1) * (W >> 1) + (x >> 1)] = f32_to_f16_bits(y_avg);
    }
}

// 2. Pyramid 2x2 luma downsample (FP16 -> FP16)
extern "C" __global__ void k_downsample_y_fp16(
    const uint16_t* __restrict__ src,
    uint16_t*       __restrict__ dst,
    int Ws, int Hs, int Wd, int Hd
) {
    int dx = blockIdx.x * blockDim.x + threadIdx.x;
    int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= Wd || dy >= Hd) return;
    int sx0 = min(dx * 2, Ws - 1), sx1 = min(dx * 2 + 1, Ws - 1);
    int sy0 = min(dy * 2, Hs - 1), sy1 = min(dy * 2 + 1, Hs - 1);
    float s = 0.25f * (
        f16_bits_to_f32(src[sy0 * Ws + sx0]) +
        f16_bits_to_f32(src[sy0 * Ws + sx1]) +
        f16_bits_to_f32(src[sy1 * Ws + sx0]) +
        f16_bits_to_f32(src[sy1 * Ws + sx1])
    );
    dst[dy * Wd + dx] = f32_to_f16_bits(s);
}

static __device__ __forceinline__ float sample_fp16_bilerp(
    const uint16_t* __restrict__ img, int W, int H, float fx, float fy
) {
    fx = fminf(fmaxf(fx, 0.0f), float(W - 1));
    fy = fminf(fmaxf(fy, 0.0f), float(H - 1));
    int x0 = int(floorf(fx)), y0 = int(floorf(fy));
    int x1 = min(x0 + 1, W - 1), y1 = min(y0 + 1, H - 1);
    float tx = fx - float(x0), ty = fy - float(y0);
    float v00 = f16_bits_to_f32(img[y0 * W + x0]);
    float v10 = f16_bits_to_f32(img[y0 * W + x1]);
    float v01 = f16_bits_to_f32(img[y1 * W + x0]);
    float v11 = f16_bits_to_f32(img[y1 * W + x1]);
    return (v00 + (v10 - v00) * tx) * (1.0f - ty) + (v01 + (v11 - v01) * tx) * ty;
}

static __device__ __forceinline__ float2 sample_flow_bilerp(
    const uint32_t* __restrict__ flow, int W, int H, float fx, float fy
) {
    fx = fminf(fmaxf(fx, 0.0f), float(W - 1));
    fy = fminf(fmaxf(fy, 0.0f), float(H - 1));
    int x0 = int(floorf(fx)), y0 = int(floorf(fy));
    int x1 = min(x0 + 1, W - 1), y1 = min(y0 + 1, H - 1);
    float tx = fx - float(x0), ty = fy - float(y0);
    auto rd = [&](int sx, int sy) -> float2 {
        uint32_t pk = flow[sy * W + sx];
        return make_float2(f16_bits_to_f32(uint16_t(pk & 0xFFFFu)), f16_bits_to_f32(uint16_t(pk >> 16)));
    };
    float2 f00 = rd(x0, y0), f10 = rd(x1, y0), f01 = rd(x0, y1), f11 = rd(x1, y1);
    float u = (f00.x + (f10.x - f00.x) * tx) * (1.0f - ty) + (f01.x + (f11.x - f01.x) * tx) * ty;
    float v = (f00.y + (f10.y - f00.y) * tx) * (1.0f - ty) + (f01.y + (f11.y - f01.y) * tx) * ty;
    return make_float2(u, v);
}

// 3. Inverse-Compositional Lucas-Kanade / GPU-DIS Optical Flow level (5x5 window, 3 GN iters)
extern "C" __global__ void k_iclk_level(
    const uint16_t* __restrict__ ref_y,
    const uint16_t* __restrict__ nbr_y,
    const uint32_t* __restrict__ prev_flow, // nullptr at coarsest level
    uint32_t*       __restrict__ out_flow,  // packed half2 (u, v)
    int W, int H, int Wp, int Hp, float flow_scale
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    float u = 0.0f, v = 0.0f;
    if (prev_flow != nullptr) {
        float px = ((float(x) + 0.5f) * float(Wp) / float(W)) - 0.5f;
        float py = ((float(y) + 0.5f) * float(Hp) / float(H)) - 0.5f;
        float2 f0 = sample_flow_bilerp(prev_flow, Wp, Hp, px, py);
        u = f0.x * flow_scale;
        v = f0.y * flow_scale;
    }

    // Precompute reference 5x5 gradients & 2x2 Hessian ONCE
    float h00 = 1e-4f, h01 = 0.0f, h11 = 1e-4f;
    float ref_patch[25], gx_patch[25], gy_patch[25];
    int k = 0;
    for (int dy = -2; dy <= 2; ++dy) {
        int sy = min(max(y + dy, 0), H - 1);
        int sym = max(sy - 1, 0), syp = min(sy + 1, H - 1);
        for (int dx = -2; dx <= 2; ++dx) {
            int sx = min(max(x + dx, 0), W - 1);
            int sxm = max(sx - 1, 0), sxp = min(sx + 1, W - 1);
            float rv = f16_bits_to_f32(ref_y[sy * W + sx]);
            float gx = 0.5f * (f16_bits_to_f32(ref_y[sy * W + sxp]) - f16_bits_to_f32(ref_y[sy * W + sxm]));
            float gy = 0.5f * (f16_bits_to_f32(ref_y[syp * W + sx]) - f16_bits_to_f32(ref_y[sym * W + sx]));
            ref_patch[k] = rv;
            gx_patch[k]  = gx;
            gy_patch[k]  = gy;
            h00 += gx * gx;
            h01 += gx * gy;
            h11 += gy * gy;
            ++k;
        }
    }
    float det = h00 * h11 - h01 * h01;
    float inv_det = (det > 1e-8f) ? (1.0f / det) : 0.0f;

    // 3 Inverse-Compositional Gauss-Newton iterations
    for (int it = 0; it < 3; ++it) {
        float b0 = 0.0f, b1 = 0.0f;
        int idx = 0;
        for (int dy = -2; dy <= 2; ++dy) {
            for (int dx = -2; dx <= 2; ++dx) {
                float nw = sample_fp16_bilerp(nbr_y, W, H, float(x + dx) + u, float(y + dy) + v);
                float err = nw - ref_patch[idx];
                b0 += err * gx_patch[idx];
                b1 += err * gy_patch[idx];
                ++idx;
            }
        }
        float du = -(h11 * b0 - h01 * b1) * inv_det;
        float dv = -(-h01 * b0 + h00 * b1) * inv_det;
        u += fminf(fmaxf(du, -2.0f), 2.0f);
        v += fminf(fmaxf(dv, -2.0f), 2.0f);
    }

    u = fminf(fmaxf(u, -32.0f), 32.0f);
    v = fminf(fmaxf(v, -32.0f), 32.0f);
    uint32_t pk = uint32_t(f32_to_f16_bits(u)) | (uint32_t(f32_to_f16_bits(v)) << 16);
    out_flow[y * W + x] = pk;
}

// 3b. 3x3 median regularization on half2 optical flow
extern "C" __global__ void k_flow_median3x3(
    const uint32_t* __restrict__ in_flow,
    uint32_t*       __restrict__ out_flow,
    int W, int H
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    float us[9], vs[9];
    int k = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        int sy = min(max(y + dy, 0), H - 1);
        for (int dx = -1; dx <= 1; ++dx) {
            int sx = min(max(x + dx, 0), W - 1);
            uint32_t pk = in_flow[sy * W + sx];
            us[k] = f16_bits_to_f32(uint16_t(pk & 0xFFFFu));
            vs[k] = f16_bits_to_f32(uint16_t(pk >> 16));
            ++k;
        }
    }
    // Partial insertion sort for median index 4
    for (int i = 1; i < 9; ++i) {
        float vu = us[i]; int j = i - 1;
        while (j >= 0 && us[j] > vu) { us[j + 1] = us[j]; --j; }
        us[j + 1] = vu;
        float vv = vs[i]; j = i - 1;
        while (j >= 0 && vs[j] > vv) { vs[j + 1] = vs[j]; --j; }
        vs[j + 1] = vv;
    }
    uint32_t pk = uint32_t(f32_to_f16_bits(us[4])) | (uint32_t(f32_to_f16_bits(vs[4])) << 16);
    out_flow[y * W + x] = pk;
}

static __device__ __forceinline__ float3 sample_ycocg_bilerp(
    const uint2* __restrict__ buf, int W, int H, float fx, float fy
) {
    fx = fminf(fmaxf(fx, 0.0f), float(W - 1));
    fy = fminf(fmaxf(fy, 0.0f), float(H - 1));
    int x0 = int(floorf(fx)), y0 = int(floorf(fy));
    int x1 = min(x0 + 1, W - 1), y1 = min(y0 + 1, H - 1);
    float tx = fx - float(x0), ty = fy - float(y0);
    float4 c00 = unpack_half4(buf[y0 * W + x0]);
    float4 c10 = unpack_half4(buf[y0 * W + x1]);
    float4 c01 = unpack_half4(buf[y1 * W + x0]);
    float4 c11 = unpack_half4(buf[y1 * W + x1]);
    auto bl = [&](float a, float b, float c, float d) {
        return (a + (b - a) * tx) * (1.0f - ty) + (c + (d - c) * tx) * ty;
    };
    return make_float3(bl(c00.x, c10.x, c01.x, c11.x),
                       bl(c00.y, c10.y, c01.y, c11.y),
                       bl(c00.z, c10.z, c01.z, c11.z));
}

static __device__ __forceinline__ float smoothstep_dn(float e0, float e1, float x) {
    float t = fminf(fmaxf((x - e0) / (e1 - e0), 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// 4. Fused Zero-Ghosting MC-TNLM + Salvi YCoCg Ray-Clipped Variance Clamping (5-frame bidirectional)
extern "C" __global__ void k_mc_tnlm_vc(
    const uint2*    __restrict__ ref_buf,
    const uint2*    __restrict__ nbr0,
    const uint2*    __restrict__ nbr1,
    const uint2*    __restrict__ nbr2,
    const uint2*    __restrict__ nbr3,
    const uint32_t* __restrict__ flow0,
    const uint32_t* __restrict__ flow1,
    const uint32_t* __restrict__ flow2,
    const uint32_t* __restrict__ flow3,
    uint2*          __restrict__ out_tmp_a, // packed half4 (Y_hat, Co_hat, Cg_hat, N_eff_Y)
    int W, int H, int Wf, int Hf,
    int n_valid_nbrs,
    float h_y, float h_c, float motion_thresh
) {
    __shared__ float s_y[18][18];
    __shared__ float s_co[18][18];
    __shared__ float s_cg[18][18];

    int tx = threadIdx.x, ty = threadIdx.y;
    int gx = blockIdx.x * 16 + tx;
    int gy = blockIdx.y * 16 + ty;

    // Cooperative 18x18 tile load of reference frame
    int tid = ty * 16 + tx;
    int bx0 = blockIdx.x * 16 - 1;
    int by0 = blockIdx.y * 16 - 1;
    for (int idx = tid; idx < 18 * 18; idx += 256) {
        int ly = idx / 18;
        int lx = idx - ly * 18;
        int sx = min(max(bx0 + lx, 0), W - 1);
        int sy = min(max(by0 + ly, 0), H - 1);
        float4 c = unpack_half4(ref_buf[sy * W + sx]);
        s_y[ly][lx]  = c.x;
        s_co[ly][lx] = c.y;
        s_cg[ly][lx] = c.z;
    }
    __syncthreads();
    if (gx >= W || gy >= H) return;

    // Local 3x3 moments for Salvi YCoCg Variance Clipping
    float m_y = 0.0f, m_co = 0.0f, m_cg = 0.0f;
    float s2_y = 0.0f, s2_co = 0.0f, s2_cg = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float vy = s_y[ty + 1 + dy][tx + 1 + dx];
            float vco = s_co[ty + 1 + dy][tx + 1 + dx];
            float vcg = s_cg[ty + 1 + dy][tx + 1 + dx];
            m_y += vy; m_co += vco; m_cg += vcg;
            s2_y += vy * vy; s2_co += vco * vco; s2_cg += vcg * vcg;
        }
    }
    m_y *= (1.0f / 9.0f); m_co *= (1.0f / 9.0f); m_cg *= (1.0f / 9.0f);
    float sig_y  = fmaxf(sqrtf(fmaxf(s2_y  * (1.0f / 9.0f) - m_y  * m_y,  0.0f)), 0.7f * h_y);
    float sig_co = fmaxf(sqrtf(fmaxf(s2_co * (1.0f / 9.0f) - m_co * m_co, 0.0f)), 0.7f * h_c);
    float sig_cg = fmaxf(sqrtf(fmaxf(s2_cg * (1.0f / 9.0f) - m_cg * m_cg, 0.0f)), 0.7f * h_c);

    // Ray-clipping half-extents (gamma_vc = 1.25 luma, 1.75 chroma)
    float ext_y  = 1.25f * sig_y  + 1e-5f;
    float ext_co = 1.75f * sig_co + 1e-5f;
    float ext_cg = 1.75f * sig_cg + 1e-5f;

    float ref_y  = s_y[ty + 1][tx + 1];
    float ref_co = s_co[ty + 1][tx + 1];
    float ref_cg = s_cg[ty + 1][tx + 1];

    float acc_y = ref_y, acc_co = ref_co, acc_cg = ref_cg;
    float wsum_y = 1.0f, wsum_c = 1.0f;

    const uint2* nbrs[4]    = {nbr0, nbr1, nbr2, nbr3};
    const uint32_t* flws[4] = {flow0, flow1, flow2, flow3};
    static constexpr float g3[9] = {
        0.0625f, 0.125f, 0.0625f,
        0.125f,  0.25f,  0.125f,
        0.0625f, 0.125f, 0.0625f
    };

    float inv_hy2 = 1.0f / fmaxf(h_y * h_y, 1e-8f);
    float inv_hyc2 = 1.0f / fmaxf((1.8f * h_y) * (1.8f * h_y), 1e-8f);
    float inv_hc2 = 1.0f / fmaxf(h_c * h_c, 1e-8f);
    float sig_y2 = 0.25f * h_y * h_y;
    float sig_c2 = 0.25f * h_c * h_c;

    float fx_f = (float(gx) + 0.5f) * 0.5f - 0.5f;
    float fy_f = (float(gy) + 0.5f) * 0.5f - 0.5f;

    for (int k = 0; k < n_valid_nbrs; ++k) {
        if (nbrs[k] == nullptr || flws[k] == nullptr) continue;

        float2 fl = sample_flow_bilerp(flws[k], Wf, Hf, fx_f, fy_f);
        float vx = fl.x * 2.0f, vy = fl.y * 2.0f;

        // Flow shear guard around moving head/eyelid edges
        float2 fl_l = sample_flow_bilerp(flws[k], Wf, Hf, fx_f - 1.0f, fy_f);
        float2 fl_r = sample_flow_bilerp(flws[k], Wf, Hf, fx_f + 1.0f, fy_f);
        float2 fl_u = sample_flow_bilerp(flws[k], Wf, Hf, fx_f, fy_f - 1.0f);
        float2 fl_d = sample_flow_bilerp(flws[k], Wf, Hf, fx_f, fy_f + 1.0f);
        float shear = hypotf((fl_r.x - fl_l.x) * 2.0f, (fl_r.y - fl_l.y) * 2.0f)
                    + hypotf((fl_d.x - fl_u.x) * 2.0f, (fl_d.y - fl_u.y) * 2.0f);

        float d_y2 = 0.0f, d_c2 = 0.0f, d_max_y = 0.0f;
        float3 nbr_center = make_float3(ref_y, ref_co, ref_cg);

        int p = 0;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                float3 nc = sample_ycocg_bilerp(nbrs[k], W, H, float(gx + dx) + vx, float(gy + dy) + vy);
                if (dx == 0 && dy == 0) nbr_center = nc;
                float ry = nc.x - s_y[ty + 1 + dy][tx + 1 + dx];
                float rco = nc.y - s_co[ty + 1 + dy][tx + 1 + dx];
                float rcg = nc.z - s_cg[ty + 1 + dy][tx + 1 + dx];
                float gw = g3[p++];
                d_y2 += gw * (ry * ry);
                d_c2 += gw * (rco * rco + rcg * rcg);
                d_max_y = fmaxf(d_max_y, fabsf(ry));
            }
        }

        // Guard 1: Hard lip/eye motion threshold + flow shear suppression
        float m_guard = smoothstep_dn(1.5f * motion_thresh, 0.6f * motion_thresh, d_max_y)
                      * expf(-(shear * shear) / (2.0f * 2.5f * 2.5f));
        if (m_guard <= 1e-4f) continue;

        // Guard 2: Separate NLM weights with cross-channel Y -> C edge protection
        float wy = expf(-fmaxf(d_y2 - 1.5f * sig_y2, 0.0f) * inv_hy2) * m_guard;
        float wc = expf(-fmaxf(d_y2 - 1.5f * sig_y2, 0.0f) * inv_hyc2
                        -fmaxf(d_c2 - 3.0f * sig_c2, 0.0f) * inv_hc2) * m_guard;

        // Guard 3: Ray-clipped Salvi YCoCg variance clamping
        float dy_v  = nbr_center.x - m_y;
        float dco_v = nbr_center.y - m_co;
        float dcg_v = nbr_center.z - m_cg;
        float kappa = fmaxf(fabsf(dy_v) / ext_y, fmaxf(fabsf(dco_v) / ext_co, fabsf(dcg_v) / ext_cg));
        float clip_s = (kappa > 1.0f) ? (1.0f / kappa) : 1.0f;
        float cy  = m_y  + dy_v  * clip_s;
        float cco = m_co + dco_v * clip_s;
        float ccg = m_cg + dcg_v * clip_s;

        acc_y  += wy * cy;  wsum_y += wy;
        acc_co += wc * cco;
        acc_cg += wc * ccg; wsum_c += wc;
    }

    out_tmp_a[gy * W + gx] = pack_half4(acc_y / wsum_y, acc_co / wsum_c, acc_cg / wsum_c, wsum_y);
}

// 5. Edge-Avoiding A-Trous Spatial Polish (steps 1, 2, 4 -> 17x17 chroma reach, zero plastic skin)
extern "C" __global__ void k_atrous_polish_step(
    const uint2* __restrict__ src_buf,
    uint2*       __restrict__ dst_buf,   // used when final_egress == 0
    float4*      __restrict__ out_lin_4k,// used when final_egress == 1
    int W, int H, int step_size,
    float h_y, float h_c, float beta_n, int filter_luma, int final_egress
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    float4 c0 = unpack_half4(src_buf[y * W + x]);
    float y0 = c0.x, co0 = c0.y, cg0 = c0.z, neff = fmaxf(c0.w, 1.0f);

    float sig_sp_y = (0.75f * h_y / sqrtf(neff)) * (1.0f - 0.80f * fminf((neff - 1.0f) * 0.25f, 1.0f));
    float sig_sp_c = 1.4f * h_c / sqrtf(neff);
    float inv_2sy2 = 1.0f / fmaxf(2.0f * sig_sp_y * sig_sp_y, 1e-8f);
    float inv_2sc2 = 1.0f / fmaxf(2.0f * sig_sp_c * sig_sp_c, 1e-8f);
    float inv_2gy2 = 1.0f / (2.0f * 0.045f * 0.045f);

    static constexpr float hat[9] = {
        0.0625f, 0.125f, 0.0625f,
        0.125f,  0.25f,  0.125f,
        0.0625f, 0.125f, 0.0625f
    };

    float ay = 0.0f, wy_sum = 0.0f;
    float aco = 0.0f, acg = 0.0f, wc_sum = 0.0f;
    int p = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        int sy = min(max(y + dy * step_size, 0), H - 1);
        for (int dx = -1; dx <= 1; ++dx) {
            int sx = min(max(x + dx * step_size, 0), W - 1);
            float4 cn = unpack_half4(src_buf[sy * W + sx]);
            float hw = hat[p++];
            float dy_diff = cn.x - y0;
            float dy2 = dy_diff * dy_diff;
            float dc2 = (cn.y - co0) * (cn.y - co0) + (cn.z - cg0) * (cn.z - cg0);

            if (filter_luma && h_y > 1e-5f) {
                float wy = hw * expf(-dy2 * inv_2sy2);
                ay += wy * cn.x;
                wy_sum += wy;
            }
            if (h_c > 1e-5f) {
                float wc = hw * expf(-dy2 * inv_2gy2 - dc2 * inv_2sc2);
                aco += wc * cn.y;
                acg += wc * cn.z;
                wc_sum += wc;
            }
        }
    }

    float yf  = (filter_luma && wy_sum > 1e-6f) ? (ay / wy_sum) : y0;
    float cof = (wc_sum > 1e-6f) ? (aco / wc_sum) : co0;
    float cgf = (wc_sum > 1e-6f) ? (acg / wc_sum) : cg0;

    if (!final_egress) {
        dst_buf[y * W + x] = pack_half4(yf, cof, cgf, neff);
    } else {
        // Inverse YCoCg -> Inverse Root-VST -> Linear AppleWG float4 (preserves negative floor)
        float t2 = yf - 0.5f * cgf;
        float ug = yf + 0.5f * cgf;
        float ub = t2 - 0.5f * cof;
        float ur = t2 + 0.5f * cof;

        float sb = sqrtf(fmaxf(beta_n, 1e-6f));
        auto inv_vst = [&](float u) -> float {
            float z = 0.5f * u + sb;
            float r = (z > 0.0f) ? (z * z - beta_n) : (-beta_n);
            return fmaxf(r, -0.05641088f);
        };
        out_lin_4k[y * W + x] = make_float4(inv_vst(ur), inv_vst(ug), inv_vst(ub), 1.0f);
    }
}
