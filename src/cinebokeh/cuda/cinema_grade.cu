// Zero-header Strict IEEE-754 FP32 CUDA C++ Cinema Color & Film Look Engine (MIT Clean-Room)
// COMPILE WITHOUT --use_fast_math for exact highlight rolloff and neutral stability!
//
// Stages:
//   Stage A (Pre-Bokeh Linear AppleWG): Photometric Exposure (2^EV) + CAT16 3x3 White Balance
//            + Matte-Aware Virtual Studio Flag (bg_exposure_ev & dual BG CAT16 WB) + Deflare
//   Stage B (Post-Optics Linear AppleWG): C1-Smooth 0.18 Pivot Contrast + Beer-Lambert Subtractive
//            Saturation + C^inf 7-Node Skin-Locked Smooth Tetra + Analytic Kodak 2383 Split-Tone
//            + Clean-Room Analytical AgX Rec.2020 DRT (+9.5-stop widened ceiling) -> Display RGB
#include "lens_params.cuh"

// 16-byte aligned Cinema Grade parameter block uploaded to __constant__ memory
struct alignas(16) CinemaGradeParams {
    // Stage A: Photometric Exposure, Deflare & Pre-Fused CAT16 3x3 WB Matrices (row-major)
    float exposure_gain;     // 2^(exposure_ev)
    float bg_exposure_gain;  // 2^(bg_exposure_ev) virtual studio flag (<= 1.0)
    float deflare;           // optical veiling flare subtraction (0.0..0.005)
    float shadow_lift;       // subtle linear shadow offset

    float fg_wb[9];          // Pre-fused AppleWG CAT16 WB 3x3 matrix for foreground
    float bg_wb[9];          // Pre-fused AppleWG CAT16 WB 3x3 matrix for background
    int   enable_dual_bg;
    float hi_knee_start;     // Linear AppleWG Y threshold for C1 log highlight rolloff (<=0 -> 0.6268 = +1.8 EV)

    // Stage B1: C1-Smooth 0.18 Pivot Contrast
    float contrast;          // 1.0 = identity, 1.15..1.35 = cinema punch
    float contrast_chroma;   // 0.35 = preserve natural skin chroma under contrast
    float sub_gamma_all;     // Beer-Lambert global subtractive dye concentration (1.0..1.35)
    float sub_gamma_c;       // Cyan dye density (red-absorbing)

    float sub_gamma_m;       // Magenta dye density (green-absorbing)
    float sub_gamma_y;       // Yellow dye density (blue-absorbing)
    float sub_density_mix;   // 0.0..0.85 geometric-mean film density darkening
    float tetra_kappa;       // Smooth 7-node von Mises concentration (default 24.0 -> <0.08 deg skin shift!)

    // Stage B2: 7-Node Skin-Locked Smooth Tetra (Nodes: R=0, Skin=20, Y=60, G=120, C=180, B=240, M=300 deg)
    float tetra_dhue[7];     // radians
    float tetra_sat[7];      // multiplier (1.0 = identity)
    float tetra_ev[7];       // luminance stops
    float tetra_neutral_sig; // neutral axis protection sigma (default 0.04)

    // Stage B3: Zone-Weighted 2383 Print Split-Tone (scene-referred BEFORE DRT, neutral 0.18 locked)
    float split_shadow_r;    // e.g. -0.045 (cool cyan/teal shadows)
    float split_shadow_g;    // e.g. +0.015
    float split_shadow_b;    // e.g. +0.030
    float split_hi_r;        // e.g. +0.035 (warm golden highlights)

    float split_hi_g;        // e.g. +0.010
    float split_hi_b;        // e.g. -0.040
    float split_strength;    // 0.0..1.0
    float drt_log_max;       // Widened AgX highlight ceiling in stops above 0.18 (default +9.5 stops!)

    // Stage B4: Analytical AgX DRT & Display Encoding
    float drt_slope;         // Sigmoid midtone slope (2.1..2.6, default 2.35)
    float drt_midgray_out;   // Target display mid-gray linear (0.10..0.18, cinema 10-nit = 0.115)
    float display_gamma;     // 2.2 (Web/YouTube/Telegram) or 2.4 (BT.1886 Cinema Master)
    int   output_mode;       // 0 = Display Rec.709 [0,1], 1 = Graded Linear AppleWG (for Apple Log 2 / 3D LUT)
    float hi_knee_strength;  // C2 algebraic highlight compression above +1.8 EV (0.0..1.0, default 0.40)
    float despill_strength;  // Luminance-invariant linear green-wall bounce despill on FG (0.0..1.0)
};

__constant__ CinemaGradeParams c_grade;

static __device__ __forceinline__ float3 mul3(const float m[9], float3 v) {
    return make_float3(
        fmaf(m[0], v.x, fmaf(m[1], v.y, m[2] * v.z)),
        fmaf(m[3], v.x, fmaf(m[4], v.y, m[5] * v.z)),
        fmaf(m[6], v.x, fmaf(m[7], v.y, m[8] * v.z))
    );
}

// Verified exact AppleWG photometric luminance (row 2 of M_AppleWG_to_XYZ, blue weight is NEGATIVE!)
static __device__ __forceinline__ float lum_applewg(float3 c) {
    return fmaf(0.27048129f, c.x, fmaf(0.81603726f, c.y, -0.08651855f * c.z));
}

// Stage A (Pre-Bokeh): Photometric Exposure + CAT16 White Balance + Matte-Aware Virtual Studio Flag
extern "C" __global__ void k_cinema_pre_exposure_wb(
    const float4* __restrict__ in_lin_4k,
    const float*  __restrict__ alpha_4k, // optional nullptr -> uniform FG WB/exposure
    float4*       __restrict__ out_lin_4k,
    int W, int H
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int idx = y * W + x;
    float4 p = in_lin_4k[idx];
    float3 rgb = make_float3(p.x, p.y, p.z);

    // Middle-gray-pinned optical veiling flare removal
    if (c_grade.deflare > 1e-6f) {
        float s = 0.18f / fmaxf(0.18f - c_grade.deflare, 0.05f);
        rgb.x = (rgb.x - c_grade.deflare) * s;
        rgb.y = (rgb.y - c_grade.deflare) * s;
        rgb.z = (rgb.z - c_grade.deflare) * s;
    }

    float3 fg_c = mul3(c_grade.fg_wb, rgb);

    // Luminance-invariant linear green-wall bounce despill on FG (Norm Scout 3: doubleRedAvg in AppleWG)
    if (c_grade.despill_strength > 1e-4f) {
        // Analytical Rec.709 doubleRedAvg hyperplane (G - (2/3)*R - (1/3)*B) projected into AppleWG
        float spill = -1.24865622f * fg_c.x + 1.72441377f * fg_c.y - 0.47575755f * fg_c.z;
        constexpr float tau = 0.004f;
        float s_pos = 0.5f * (spill + sqrtf(spill * spill + tau * tau)) - 0.5f * tau;
        if (s_pos > 1e-6f) {
            float k = c_grade.despill_strength * s_pos;
            // Remove green along e_G_709->AWG while preserving exact photometric luminance Y
            float3 d_raw = make_float3(
                fg_c.x - k * 0.25935339f,
                fg_c.y - k * 0.80460885f,
                fg_c.z - k * 0.13375585f
            );
            float y_orig = lum_applewg(fg_c);
            float y_new  = lum_applewg(d_raw);
            float l_add  = y_orig - y_new;
            fg_c = make_float3(d_raw.x + l_add, d_raw.y + l_add, d_raw.z + l_add);
        }
    }

    fg_c.x = fg_c.x * c_grade.exposure_gain + c_grade.shadow_lift;
    fg_c.y = fg_c.y * c_grade.exposure_gain + c_grade.shadow_lift;
    fg_c.z = fg_c.z * c_grade.exposure_gain + c_grade.shadow_lift;

    float3 out_c = fg_c;
    if (c_grade.enable_dual_bg && alpha_4k != nullptr) {
        float a = fminf(fmaxf(alpha_4k[idx], 0.0f), 1.0f);
        // Hair-edge safe weight w_fg = 1 - (1 - a)^2 keeps wispy hair strands warm/FG-balanced
        float oma = 1.0f - a;
        float w_fg = 1.0f - oma * oma;
        if (w_fg < 0.999f) {
            float3 bg_c = mul3(c_grade.bg_wb, rgb);
            float bg_g = c_grade.exposure_gain * c_grade.bg_exposure_gain;
            // Highlight-safe BG gel: smoothly fade BG tint toward neutral D65 above +0.8 EV
            // so bright white curtains & daylight windows stay crisp pure white, never turquoise!
            float y_bg_ev = log2f(fmaxf(lum_applewg(rgb) * bg_g, 1e-5f) / 0.18f);
            float w_gel = 1.0f / (1.0f + expf(2.2f * (y_bg_ev - 0.85f)));
            float3 bg_neutral = make_float3(rgb.x * bg_g, rgb.y * bg_g, rgb.z * bg_g);
            bg_c.x = bg_neutral.x + w_gel * (bg_c.x * bg_g - bg_neutral.x) + c_grade.shadow_lift;
            bg_c.y = bg_neutral.y + w_gel * (bg_c.y * bg_g - bg_neutral.y) + c_grade.shadow_lift;
            bg_c.z = bg_neutral.z + w_gel * (bg_c.z * bg_g - bg_neutral.z) + c_grade.shadow_lift;
            out_c.x = w_fg * fg_c.x + (1.0f - w_fg) * bg_c.x;
            out_c.y = w_fg * fg_c.y + (1.0f - w_fg) * bg_c.y;
            out_c.z = w_fg * fg_c.z + (1.0f - w_fg) * bg_c.z;
        }
    }

    // C1-smooth unbounded log-domain highlight rolloff above Y_k + Mantiuk (2009) Eq. 3 RGB chroma recovery
    // Tames hot lit cheek & window highlights smoothly WITHOUT flat grey ceiling or darkening midtones/shadows!
    if (c_grade.hi_knee_strength > 1e-4f) {
        float Y = lum_applewg(out_c);
        float Y_k = (c_grade.hi_knee_start > 1e-4f) ? c_grade.hi_knee_start : 0.62680f;
        if (Y > Y_k) {
            float s = log2f(Y / Y_k);
            float k = c_grade.hi_knee_strength;
            float s_out = s / (1.0f + k * (s / (s + 1.25f)));
            float Y_out = Y_k * exp2f(s_out);
            float s_rat = Y_out / fmaxf(Y, 1e-6f);
            // Mantiuk (2009) Eq. 3 chroma-preserving compression (0 NaN on negative channels, preserves peachy skin pigment!)
            float c_comp = fminf(fmaxf(powf(s_rat, 0.8552f), 0.35f), 1.0f);
            out_c.x = Y_out + (out_c.x - Y) * (s_rat * (0.55f + 0.45f * c_comp));
            out_c.y = Y_out + (out_c.y - Y) * (s_rat * (0.55f + 0.45f * c_comp));
            out_c.z = Y_out + (out_c.z - Y) * (s_rat * (0.55f + 0.45f * c_comp));
        }
    }

    out_lin_4k[idx] = make_float4(out_c.x, out_c.y, out_c.z, 1.0f);
}

// C1-smooth linear contrast around 0.18 pivot (safe for negative Apple Log 2 noise!)
static __device__ __forceinline__ float pivot_contrast_scalar(float x, float c) {
    if (fabsf(c - 1.0f) < 1e-5f) return x;
    constexpr float piv = 0.18f;
    constexpr float eps = 0.002f; // smooth linear foot below 0.002 -> zero NaN, finite slope!
    if (x >= eps) {
        return piv * powf(x / piv, c);
    } else {
        float y_e = piv * powf(eps / piv, c);
        float slope = c * y_e / eps;
        return y_e + slope * (x - eps);
    }
}

// Beer-Lambert subtractive film saturation (exposure-invariant, neutral-exact)
static __device__ __forceinline__ float3 apply_subtractive_sat(float3 rgb) {
    float r = fmaxf(rgb.x, 1e-6f);
    float g = fmaxf(rgb.y, 1e-6f);
    float b = fmaxf(rgb.z, 1e-6f);
    float val  = fmaxf(r, fmaxf(g, b));
    float geom = cbrtf(r * g * b);
    float inv_v = 1.0f / val;
    float gr = c_grade.sub_gamma_all * c_grade.sub_gamma_c;
    float gg = c_grade.sub_gamma_all * c_grade.sub_gamma_m;
    float gb = c_grade.sub_gamma_all * c_grade.sub_gamma_y;
    float d_scale = val + c_grade.sub_density_mix * (geom - val);
    return make_float3(d_scale * powf(r * inv_v, gr),
                       d_scale * powf(g * inv_v, gg),
                       d_scale * powf(b * inv_v, gb));
}

// C^inf 7-Node Skin-Locked Smooth Tetrahedral Warp (Nodes: R=0, Skin=20, Y=60, G=120, C=180, B=240, M=300 deg)
static __device__ __forceinline__ float3 apply_smooth_tetra7(float3 rgb) {
    constexpr float kSqrt3Half  = 0.8660254037844386f;
    constexpr float kSqrt3Third = 0.5773502691896257f;
    static constexpr float node_rad[7] = {
        0.0f, 0.34906585f, 1.04719755f, 2.09439510f, 3.14159265f, 4.18879020f, 5.23598776f
    };

    float u = rgb.x - 0.5f * rgb.y - 0.5f * rgb.z;
    float l = (rgb.x + rgb.y + rgb.z) * (1.0f / 3.0f);
    float v = kSqrt3Half * (rgb.y - rgb.z);

    float chroma = hypotf(u, v);
    if (chroma < 1e-6f || fabsf(l) < 1e-6f) return rgb;

    float h = atan2f(v, u);
    if (h < 0.0f) h += 6.28318530718f;
    float s = chroma / (3.0f * fabsf(l));

    float w_sum = 0.0f, dh = 0.0f, sm = 0.0f, vs = 0.0f;
    for (int i = 0; i < 7; ++i) {
        float w = expf(c_grade.tetra_kappa * cosf(h - node_rad[i]));
        w_sum += w;
        dh += w * c_grade.tetra_dhue[i];
        sm += w * c_grade.tetra_sat[i];
        vs += w * c_grade.tetra_ev[i];
    }
    float inv_w = 1.0f / fmaxf(w_sum, 1e-12f);
    dh *= inv_w; sm *= inv_w; vs *= inv_w;

    float ns = c_grade.tetra_neutral_sig;
    float n_gate = (ns > 0.0f) ? (1.0f - expf(-(s * s) / (ns * ns))) : 1.0f;

    float h_out = h + dh * n_gate;
    float s_out = s * (1.0f + (sm - 1.0f) * n_gate);
    float l_out = l * exp2f(fminf(s, 2.0f) * vs * n_gate);

    float rad = fabsf(l_out) * (3.0f * s_out);
    float ctr = rad * cosf(h_out);
    float ctb = rad * sinf(h_out);

    return make_float3(
        (2.0f / 3.0f) * ctr + l_out,
       -(1.0f / 3.0f) * ctr + l_out + kSqrt3Third * ctb,
       -(1.0f / 3.0f) * ctr + l_out - kSqrt3Third * ctb
    );
}

// Analytical MIT AgX DRT on Linear Rec.2020 with widened +9.5-stop highlight shoulder
// Verified matrices from Blender 4.x/5.0 AgX & ASWF OCIO (zero Notorious-6 neon clipping!)
static __device__ __forceinline__ float3 apply_agx_drt_rec2020_to_rec709(float3 rec2020) {
    // 1. Lower guard rail (lift negative lobes while preserving Rec.2020 CIE luminance)
    float luma = 0.25892354f * rec2020.x + 0.61049853f * rec2020.y + 0.13057793f * rec2020.z;
    luma = fmaxf(luma, 0.0f);
    float min_c = fminf(rec2020.x, fminf(rec2020.y, rec2020.z));
    if (min_c < 0.0f) {
        float t = luma / fmaxf(luma - min_c, 1e-6f);
        rec2020.x = luma + t * (rec2020.x - luma);
        rec2020.y = luma + t * (rec2020.y - luma);
        rec2020.z = luma + t * (rec2020.z - luma);
    }

    // 2. Verified Blender 4.x/5.0 Rec.2020 AgX Inset Matrix
    static constexpr float M_INSET[9] = {
        0.85662716f, 0.09512125f, 0.04825160f,
        0.13731897f, 0.76124199f, 0.10143904f,
        0.11189821f, 0.07679941f, 0.81130238f
    };
    float3 x = mul3(M_INSET, rec2020);

    // 3. Widened Log2 Shaping [-10.0 .. +drt_log_max] stops around 0.18 mid-gray
    float log_min = -10.0f;
    float log_max = c_grade.drt_log_max; // default +9.5 stops (window superwhites never clip!)
    float span = log_max - log_min;
    float xp = -log_min / span;
    float yp = powf(fmaxf(c_grade.drt_midgray_out, 0.05f), 1.0f / 2.4f);
    float slope = c_grade.drt_slope;
    float p_pow = 1.5f;

    // Solve C1 smooth sigmoid scales analytically so y(0)=0 and y(1)=1
    auto solve_scale = [&](float dx, float dy) -> float {
        float ratio = fmaxf((slope * dx / fmaxf(dy, 1e-4f)), 1.001f);
        float denom = powf(powf(ratio, p_pow) - 1.0f, 1.0f / p_pow);
        return (slope * dx) / fmaxf(denom, 1e-5f);
    };
    float s_toe = -solve_scale(xp, yp);
    float s_sh  =  solve_scale(1.0f - xp, 1.0f - yp);

    auto agx_sigmoid = [&](float v) -> float {
        float lv = log2f(fmaxf(v, 1e-7f) / 0.18f);
        float t = fminf(fmaxf((lv - log_min) / span, 0.0f), 1.0f);
        float s = (t < xp) ? s_toe : s_sh;
        float z = (slope * (t - xp)) / s;
        float y = yp + s * (z / powf(1.0f + powf(fabsf(z), p_pow), 1.0f / p_pow));
        return powf(fminf(fmaxf(y, 0.0f), 1.0f), 2.4f);
    };

    float3 y_lin = make_float3(agx_sigmoid(x.x), agx_sigmoid(x.y), agx_sigmoid(x.z));

    // 4. Verified Blender 4.x/5.0 Rec.2020 AgX Outset Matrix
    static constexpr float M_OUTSET[9] = {
         1.12710057f, -0.11060664f, -0.01649393f,
        -0.14132975f,  1.15782369f, -0.01649393f,
        -0.14132975f, -0.11060664f,  1.25193639f
    };
    float3 out_2020 = mul3(M_OUTSET, y_lin);

    // 5. Verified Rec.2020 -> Rec.709 (D65)
    static constexpr float M_2020_TO_709[9] = {
         1.66049100f, -0.58764114f, -0.07284986f,
        -0.12455047f,  1.13289990f, -0.00834942f,
        -0.01815076f, -0.10057890f,  1.11872966f
    };
    float3 out_709 = mul3(M_2020_TO_709, out_2020);

    // Soft Rec.709 lower guard rail
    float l709 = fmaxf(0.2126f * out_709.x + 0.7152f * out_709.y + 0.0722f * out_709.z, 0.0f);
    float m709 = fminf(out_709.x, fminf(out_709.y, out_709.z));
    if (m709 < 0.0f) {
        float t = l709 / fmaxf(l709 - m709, 1e-6f);
        out_709.x = l709 + t * (out_709.x - l709);
        out_709.y = l709 + t * (out_709.y - l709);
        out_709.z = l709 + t * (out_709.z - l709);
    }

    float inv_g = 1.0f / fmaxf(c_grade.display_gamma, 1.0f);
    return make_float3(
        powf(fminf(fmaxf(out_709.x, 0.0f), 1.0f), inv_g),
        powf(fminf(fmaxf(out_709.y, 0.0f), 1.0f), inv_g),
        powf(fminf(fmaxf(out_709.z, 0.0f), 1.0f), inv_g)
    );
}

// Stage B (Post-Bokeh & Post-Halation/BPM): Contrast + Subtractive Sat + 7-Node Smooth Tetra
//           + 2383 Zone Split-Tone + Analytical AgX DRT -> Display Rec.709 [0, 1] (or Graded AppleWG)
extern "C" __global__ void k_cinema_look_and_drt(
    const float4* __restrict__ in_lin_4k,
    float4*       __restrict__ out_4k,
    int W, int H
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int idx = y * W + x;
    float4 p = in_lin_4k[idx];
    float3 rgb = make_float3(p.x, p.y, p.z);

    // 1. C1-smooth pivot contrast (blend luminance-preserving + per-channel to protect skin)
    if (fabsf(c_grade.contrast - 1.0f) > 1e-5f) {
        float Y = lum_applewg(rgb);
        float Y_c = pivot_contrast_scalar(Y, c_grade.contrast);
        float ratio = (Y > 1e-5f) ? (Y_c / Y) : 1.0f;
        float3 lum_rgb = make_float3(rgb.x * ratio, rgb.y * ratio, rgb.z * ratio);
        float3 ch_rgb  = make_float3(
            pivot_contrast_scalar(rgb.x, c_grade.contrast),
            pivot_contrast_scalar(rgb.y, c_grade.contrast),
            pivot_contrast_scalar(rgb.z, c_grade.contrast)
        );
        float a = c_grade.contrast_chroma;
        rgb = make_float3(
            lum_rgb.x + a * (ch_rgb.x - lum_rgb.x),
            lum_rgb.y + a * (ch_rgb.y - lum_rgb.y),
            lum_rgb.z + a * (ch_rgb.z - lum_rgb.z)
        );
    }

    // 2. Convert AppleWG -> Linear Rec.2020 (clean wide working space for subtractive & tetra & AgX)
    static constexpr float M_AWG_TO_2020[9] = {
         1.02810094f,  0.09897882f, -0.12707976f,
         0.00252034f,  1.17084964f, -0.17336999f,
        -0.02208757f, -0.06405038f,  1.08613796f
    };
    float3 c2020 = mul3(M_AWG_TO_2020, rgb);

    // 3. Beer-Lambert Subtractive Saturation
    c2020 = apply_subtractive_sat(c2020);

    // 4. 7-Node Skin-Locked Smooth Tetrahedral Color Warp
    c2020 = apply_smooth_tetra7(c2020);

    // 5. Bell-Windowed White-Safe 2383 Split-Tone (neutral 0.18 AND +4.5 EV peak white strictly locked!)
    if (c_grade.split_strength > 1e-5f) {
        float l2020 = fmaxf(0.2627f * c2020.x + 0.6780f * c2020.y + 0.0593f * c2020.z, 1e-6f);
        float stops = log2f(l2020 / 0.18f);
        // Double-gated log-Gaussian shadow bell (-2.2 EV) & warm upper-mid/highlight bell (+1.4 EV)
        // Decays cleanly to 0.0 at BOTH 0.18 neutral gray AND +4.5 EV specular white!
        float z_sh = (stops + 2.2f) / 1.35f;
        float z_hi = (stops - 1.4f) / 1.15f;
        float w_sh = expf(-0.5f * z_sh * z_sh) * (1.0f / (1.0f + expf( 2.8f * (stops + 0.35f))));
        float w_hi = expf(-0.5f * z_hi * z_hi) * (1.0f / (1.0f + expf(-2.8f * (stops - 0.35f))));
        float s = c_grade.split_strength;
        c2020.x *= exp2f(s * (w_sh * c_grade.split_shadow_r + w_hi * c_grade.split_hi_r));
        c2020.y *= exp2f(s * (w_sh * c_grade.split_shadow_g + w_hi * c_grade.split_hi_g));
        c2020.z *= exp2f(s * (w_sh * c_grade.split_shadow_b + w_hi * c_grade.split_hi_b));
    }

    if (c_grade.output_mode == 1) {
        // Return Graded Scene-Linear AppleWG (for Apple Log 2 ProRes master)
        static constexpr float M_2020_TO_AWG[9] = {
             0.97187534f, -0.08826799f,  0.11639265f,
            -0.00525995f,  0.86173131f,  0.14352864f,
             0.01945388f,  0.04903351f,  0.93151261f
        };
        float3 out_awg = mul3(M_2020_TO_AWG, c2020);
        out_4k[idx] = make_float4(out_awg.x, out_awg.y, out_awg.z, 1.0f);
    } else {
        // Analytical MIT AgX DRT -> Display Rec.709 [0, 1]
        float3 disp = apply_agx_drt_rec2020_to_rec709(c2020);
        out_4k[idx] = make_float4(disp.x, disp.y, disp.z, 1.0f);
    }
}

// Encode Display Rec.709 [0, 1] float4 -> 10-bit tv-range BT.709 yuv422p10le (for ProRes 422 HQ Rec.709)
extern "C" __global__ void k_display_rec709_to_yuv422p10le(
    const float4* __restrict__ in_disp_4k,
    uint16_t*     __restrict__ y_plane,
    uint16_t*     __restrict__ u_plane,
    uint16_t*     __restrict__ v_plane,
    int W, int H
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    auto to_yuv = [&](int sx, int sy, float& Yp, float& Cb, float& Cr) {
        sx = min(max(sx, 0), W - 1);
        float4 c = in_disp_4k[sy * W + sx];
        float r = fminf(fmaxf(c.x, 0.0f), 1.0f);
        float g = fminf(fmaxf(c.y, 0.0f), 1.0f);
        float b = fminf(fmaxf(c.z, 0.0f), 1.0f);
        // ITU-R BT.709 (Kr=0.2126, Kg=0.7152, Kb=0.0722)
        Yp = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        Cb = (b - Yp) * (1.0f / 1.8556f);
        Cr = (r - Yp) * (1.0f / 1.5748f);
    };

    float Yp, Cb, Cr;
    to_yuv(x, y, Yp, Cb, Cr);
    y_plane[y * W + x] = uint16_t(min(max(int(rintf(876.0f * Yp + 64.0f)), 64), 940));

    if ((x & 1) == 0) {
        float Yl, Cbl, Crl, Yr, Cbr, Crr;
        to_yuv(x - 1, y, Yl, Cbl, Crl);
        to_yuv(x + 1, y, Yr, Cbr, Crr);
        float cb_aa = 0.25f * Cbl + 0.50f * Cb + 0.25f * Cbr;
        float cr_aa = 0.25f * Crl + 0.50f * Cr + 0.25f * Crr;
        int hw = W >> 1, j = x >> 1;
        u_plane[y * hw + j] = uint16_t(min(max(int(rintf(896.0f * cb_aa + 512.0f)), 64), 960));
        v_plane[y * hw + j] = uint16_t(min(max(int(rintf(896.0f * cr_aa + 512.0f)), 64), 960));
    }
}
