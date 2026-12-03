#include <metal_stdlib>
using namespace metal;
using namespace metal::raytracing;

constant float PI_F                = 3.14159265358979323846f;
constant float INV_SQRT2_F         = 0.70710678118654752440f;
constant float INV_SPEED_LIGHT     = 1.0f / 299792458.0f;
constant float ZEEMAN_COEFF        = 5.78838180123e-5f / 1239.8419738620933f;
constant float GAUSS_CUTOFF        = 5.5f;

constant uint MAT_ABSORBING           = 0;
constant uint MAT_ROUGH_CONDUCTOR     = 1;
constant uint MAT_CONDUCTOR           = 2;
constant uint MAT_LAMBERT             = 3;
constant uint MAT_DIELECTRIC          = 4;
constant uint MAT_UNIFORM_EMITTER     = 5;
constant uint MAT_POLARISED_MIXTURE           = 6;
constant uint MAT_THIN_FILM_CONDUCTOR         = 7;
constant uint MAT_ANISOTROPIC_ROUGH_CONDUCTOR = 8;
constant uint MAT_MEASURED_MUELLER_BRDF       = 9;

constant uint LINESHAPE_GAUSSIAN     = 0;
constant uint LINESHAPE_ZEEMAN       = 1;
constant uint LINESHAPE_PARAM_ZEEMAN = 2;
constant uint LINESHAPE_STARK        = 3;

constant uint ZEEMAN_PI            = 0;
constant uint ZEEMAN_SIGMA         = 1;
constant uint ZEEMAN_NO            = 2;

constant uint CONT_KNOTS           = 32;

constant uchar TRI_FLAG_HAS_LINE       = 1u;
constant uchar TRI_FLAG_HAS_AXISYM_VEL = 2u;
constant uchar TRI_FLAG_HAS_NONZERO_B  = 4u;
constant uchar TRI_FLAG_HAS_CONT       = 8u;

struct StokesParams {
    uint   cur_samples;
    uint   sample_offset;
    uint   bins;
    uint   nx;

    uint   ny;
    uint   max_depth;
    uint   has_plasma;
    uint   n_lines;

    float  min_wavelength;
    float  max_wavelength;
    float  delta_wavelength;
    uint   seed;

    uint   has_continuum;
    uint   has_bfield;
    uint   grid_dim;
    uint   bgrid_dim;

    float  cyl_r_out;
    float  cyl_z_min;
    float  cyl_z_max;
    float  mesh_r_min;

    float  mesh_r_max;
    float  mesh_z_min;
    float  mesh_z_max;
    float  obs_is_fibre;

    float4 w2p_row0;
    float4 w2p_row1;
    float4 w2p_row2;

    // Observer geometry (0D chord or 2D PinholeCamera)
    float4 obs_origin_a;   // 0D: origin + radius;         2D: origin + image_start_x
    float4 obs_right_b;    // 0D: right  + cos_max;        2D: right  + image_start_y
    float4 obs_up_c;       // 0D: up     + 0;              2D: up     + pixel_delta
    float4 obs_fwd_sens;   // 0D/2D: forward + sensitivity

    // Detector polarization reference axis & 4x4 detector Mueller matrix
    float4 det_ref_axis;   // xyz = unit world ref_axis
    float4 det_m0;
    float4 det_m1;
    float4 det_m2;
    float4 det_m3;
};

struct InstanceInfo {
    uint   mesh_id;
    uint   material_id;
    uint   smoothing;
    uint   has_vnormals;
    float4 nmat_row0;
    float4 nmat_row1;
    float4 nmat_row2;
};

struct MeshInfo {
    uint vertex_offset;
    uint tri_offset;
    uint vnorm_offset;
    uint vnorm_tri_offset;
};

struct MaterialInfo {
    uint  type;
    float roughness;
    uint  nk_offset;
    uint  pad;
};

struct LineMeta {
    float wavelength;
    uint  lineshape_type;
    uint  zeeman_pol;
    float alpha;
};

inline uint pcg_next(thread uint &state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

inline float rand_uniform(thread uint &state) {
    return float(pcg_next(state) >> 8u) * (1.0f / 16777216.0f);
}

inline float fast_erfc_pos(float x) {
    float t = 1.0f / (1.0f + 0.3275911f * x);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f
               + t * (-1.453152027f + t * 1.061405429f))));
    return poly * exp(-x * x);
}

inline float fast_erf(float x) {
    float e = fast_erfc_pos(fabs(x));
    return (x >= 0.0f) ? (1.0f - e) : (e - 1.0f);
}

// ============================================================================
// Stokes-Mueller math (matches raysect/optical/stokes.pyx conventions exactly)
inline float3 default_ref_axis(float3 k) {
    float3 kn = normalize(k);
    float3 a = (fabs(kn.z) < 0.9f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    return normalize(a - dot(a, kn) * kn);
}

inline float3 compute_s_axis(float3 k, float3 n) {
    float3 s = cross(k, n);
    float len2 = dot(s, s);
    if (len2 < 1e-12f) return default_ref_axis(k);
    return s * rsqrt(len2);
}

inline void mueller_mul(const thread float A[16], const thread float B[16], thread float C[16]) {
    float tmp[16];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            tmp[4 * i + j] =
                A[4 * i + 0] * B[0 + j] +
                A[4 * i + 1] * B[4 + j] +
                A[4 * i + 2] * B[8 + j] +
                A[4 * i + 3] * B[12 + j];
        }
    }
    for (int i = 0; i < 16; ++i) C[i] = tmp[i];
}

inline float4 mueller_apply(const thread float M[16], float4 S) {
    return float4(
        M[0] * S.x + M[1] * S.y + M[2] * S.z + M[3] * S.w,
        M[4] * S.x + M[5] * S.y + M[6] * S.z + M[7] * S.w,
        M[8] * S.x + M[9] * S.y + M[10] * S.z + M[11] * S.w,
        M[12] * S.x + M[13] * S.y + M[14] * S.z + M[15] * S.w
    );
}

inline void rotation_mueller_from_axes(float3 k, float3 e1_from, float3 e1_to, thread float M[16]) {
    float3 kn = normalize(k);
    float3 e2_from = cross(kn, e1_from);
    float c = clamp(dot(e1_from, e1_to), -1.0f, 1.0f);
    float s = clamp(dot(e2_from, e1_to), -1.0f, 1.0f);
    float c2 = 2.0f * c * c - 1.0f;
    float s2 = 2.0f * s * c;
    for (int i = 0; i < 16; ++i) M[i] = 0.0f;
    M[0] = 1.0f;
    M[5] = c2;  M[6] = s2;
    M[9] = -s2; M[10] = c2;
    M[15] = 1.0f;
}

inline void fresnel_conductor_mueller(float cos_i, float n, float k_ext, thread float M[16]) {
    float c = clamp(cos_i, 0.0f, 1.0f);
    float s2 = 1.0f - c * c;
    float n2_re = n * n - k_ext * k_ext;
    float n2_im = 2.0f * n * k_ext;
    float z_re = n2_re - s2;
    float z_im = n2_im;
    float z_mag = sqrt(z_re * z_re + z_im * z_im);
    float a = sqrt(max(0.0f, 0.5f * (z_mag + z_re)));
    float b = sqrt(max(0.0f, 0.5f * (z_mag - z_re)));

    float den_s2 = (c + a) * (c + a) + b * b;
    float rs_re = -1.0f, rs_im = 0.0f;
    if (den_s2 > 0.0f) {
        rs_re = ((c - a) * (c + a) - b * b) / den_s2;
        rs_im = (-2.0f * c * b) / den_s2;
    }

    float nc_re = n2_re * c;
    float nc_im = n2_im * c;
    float den_p2 = (nc_re + a) * (nc_re + a) + (nc_im + b) * (nc_im + b);
    float rp_re = -1.0f, rp_im = 0.0f;
    if (den_p2 > 0.0f) {
        rp_re = ((nc_re - a) * (nc_re + a) + (nc_im - b) * (nc_im + b)) / den_p2;
        rp_im = ((nc_im - b) * (nc_re + a) - (nc_re - a) * (nc_im + b)) / den_p2;
    }

    float Rs = rs_re * rs_re + rs_im * rs_im;
    float Rp = rp_re * rp_re + rp_im * rp_im;
    float C  = rs_re * rp_re + rs_im * rp_im;
    float S  = rs_im * rp_re - rs_re * rp_im;

    for (int i = 0; i < 16; ++i) M[i] = 0.0f;
    M[0]  = 0.5f * (Rs + Rp);
    M[1]  = 0.5f * (Rs - Rp);
    M[4]  = 0.5f * (Rs - Rp);
    M[5]  = 0.5f * (Rs + Rp);
    M[10] = C;  M[11] = -S;
    M[14] = S;  M[15] = C;
}

inline void fresnel_dielectric_mueller(
    float cos_i, float eta_i, float eta_t,
    thread float M_refl[16], thread float M_trans[16], thread float &r_unpol
) {
    float c = clamp(cos_i, 0.0f, 1.0f);
    float s2 = 1.0f - c * c;
    float eta = eta_i / max(1e-6f, eta_t);
    float sin_t2 = eta * eta * s2;
    for (int i = 0; i < 16; ++i) { M_refl[i] = 0.0f; M_trans[i] = 0.0f; }

    if (sin_t2 >= 1.0f) {
        // Total internal reflection with exact continuous complex phase shift
        float b = sqrt(max(0.0f, sin_t2 - 1.0f));
        float ic = eta_i * c, tb = eta_t * b;
        float den_s = ic * ic + tb * tb;
        float rs_re = (den_s > 0.0f) ? ((ic * ic - tb * tb) / den_s) : -1.0f;
        float rs_im = (den_s > 0.0f) ? ((-2.0f * ic * tb) / den_s) : 0.0f;
        float tc = eta_t * c, ib = eta_i * b;
        float den_p = tc * tc + ib * ib;
        float rp_re = (den_p > 0.0f) ? ((tc * tc - ib * ib) / den_p) : -1.0f;
        float rp_im = (den_p > 0.0f) ? ((-2.0f * tc * ib) / den_p) : 0.0f;
        float C = rs_re * rp_re + rs_im * rp_im;
        float S = rs_im * rp_re - rs_re * rp_im;
        M_refl[0] = 1.0f; M_refl[5] = 1.0f;
        M_refl[10] = C; M_refl[11] = -S;
        M_refl[14] = S; M_refl[15] = C;
        r_unpol = 1.0f;
        return;
    }

    float cos_t = sqrt(max(0.0f, 1.0f - sin_t2));
    float rs = (eta_i * c - eta_t * cos_t) / (eta_i * c + eta_t * cos_t);
    float rp = (eta_t * c - eta_i * cos_t) / (eta_t * c + eta_i * cos_t);
    float Rs = rs * rs, Rp = rp * rp, C = rs * rp;
    M_refl[0] = 0.5f * (Rs + Rp); M_refl[1] = 0.5f * (Rs - Rp);
    M_refl[4] = 0.5f * (Rs - Rp); M_refl[5] = 0.5f * (Rs + Rp);
    M_refl[10] = C; M_refl[15] = C;
    r_unpol = M_refl[0];

    float Ts = 1.0f - Rs, Tp = 1.0f - Rp;
    float ts_tp = sqrt(max(0.0f, Ts * Tp));
    M_trans[0] = 0.5f * (Ts + Tp); M_trans[1] = 0.5f * (Ts - Tp);
    M_trans[4] = 0.5f * (Ts - Tp); M_trans[5] = 0.5f * (Ts + Tp);
    M_trans[10] = ts_tp; M_trans[15] = ts_tp;
}

inline float2 cmul_f2(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
inline float2 cdiv_f2(float2 a, float2 b) {
    float d = max(1e-20f, b.x * b.x + b.y * b.y);
    return float2((a.x * b.x + a.y * b.y) / d, (a.y * b.x - a.x * b.y) / d);
}
inline float2 csqrt_pos_im(float2 z) {
    float mag = sqrt(z.x * z.x + z.y * z.y);
    float re = sqrt(max(0.0f, 0.5f * (mag + z.x)));
    float im = sqrt(max(0.0f, 0.5f * (mag - z.x)));
    if (z.y < 0.0f) im = -im;
    return (im < 0.0f) ? float2(-re, -im) : float2(re, im);
}

inline void fresnel_thin_film_mueller(
    float cos_i, float wl_nm, float n1, float k1, float d_nm, float n2, float k2,
    thread float M[16]
) {
    float c = clamp(cos_i, 0.0f, 1.0f);
    float s2 = 1.0f - c * c;
    float2 n1_sq = float2(n1 * n1 - k1 * k1, 2.0f * n1 * k1);
    float2 n2_sq = float2(n2 * n2 - k2 * k2, 2.0f * n2 * k2);
    float2 c1 = csqrt_pos_im(float2(n1_sq.x - s2, n1_sq.y));
    float2 c2 = csqrt_pos_im(float2(n2_sq.x - s2, n2_sq.y));
    float2 c0 = float2(c, 0.0f);

    float2 r01_s = cdiv_f2(c0 - c1, c0 + c1);
    float2 r01_p = cdiv_f2(n1_sq * c - c1, n1_sq * c + c1);
    float2 r12_s = cdiv_f2(c1 - c2, c1 + c2);
    float2 r12_p = cdiv_f2(cmul_f2(n2_sq, c1) - cmul_f2(n1_sq, c2), cmul_f2(n2_sq, c1) + cmul_f2(n1_sq, c2));

    float2 beta = c1 * (2.0f * PI_F * d_nm / max(1e-6f, wl_nm));
    float atten = exp(-2.0f * beta.y);
    float2 phase = float2(atten * cos(2.0f * beta.x), atten * sin(2.0f * beta.x));

    float2 rs = cdiv_f2(r01_s + cmul_f2(r12_s, phase), float2(1.0f, 0.0f) + cmul_f2(cmul_f2(r01_s, r12_s), phase));
    float2 rp = cdiv_f2(r01_p + cmul_f2(r12_p, phase), float2(1.0f, 0.0f) + cmul_f2(cmul_f2(r01_p, r12_p), phase));

    float Rs = rs.x * rs.x + rs.y * rs.y;
    float Rp = rp.x * rp.x + rp.y * rp.y;
    float C  = rs.x * rp.x + rs.y * rp.y;
    float S  = rs.y * rp.x - rs.x * rp.y;
    for (int i = 0; i < 16; ++i) M[i] = 0.0f;
    M[0]  = 0.5f * (Rs + Rp); M[1]  = 0.5f * (Rs - Rp);
    M[4]  = 0.5f * (Rs - Rp); M[5]  = 0.5f * (Rs + Rp);
    M[10] = C; M[11] = -S;
    M[14] = S; M[15] = C;
}

inline float smith_g1_aniso_ggx(float vx, float vy, float vz, float ax, float ay) {
    if (vz <= 0.0f) return 0.0f;
    float a2_tan2 = (ax * ax * vx * vx + ay * ay * vy * vy) / max(1e-12f, vz * vz);
    return 2.0f / (1.0f + sqrt(1.0f + a2_tan2));
}

inline void interp_grid_f2(device const float2 *tbl, uint base, uint n, float x, thread uint &i0, thread uint &i1, thread float &w) {
    if (n <= 1u || x <= tbl[base].x) { i0 = 0u; i1 = 0u; w = 0.0f; return; }
    if (x >= tbl[base + n - 1u].x) { i0 = n - 1u; i1 = n - 1u; w = 0.0f; return; }
    uint lo = 0u, hi = n - 1u;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) >> 1u;
        if (tbl[base + mid].x <= x) lo = mid; else hi = mid;
    }
    i0 = lo; i1 = hi;
    float x0 = tbl[base + lo].x, x1 = tbl[base + hi].x;
    w = (x - x0) / max(1e-12f, x1 - x0);
}

inline void load_mueller_cell(device const float2 *tbl, uint tab_base, uint cell, thread float M[16]) {
    uint off = tab_base + cell * 8u;
    for (uint k = 0u; k < 8u; ++k) {
        float2 v = tbl[off + k];
        M[2u * k] = v.x;
        M[2u * k + 1u] = v.y;
    }
}

constant uint MAX_STOKES_BOUNCES = 16u;

struct StokesBounce {
    uint  mat_id;
    uint  flags;     // bit0=exiting, bit1=is_refl/spec, bit2=is_depol_diff, bit3=prebaked_M
    float cos_i;
    float weight;
    float R_out[16];
};

inline float2 sample_nk_knot(
    device const float2 *nk_table, uint base_off, float wl, constant StokesParams &params
) {
    float span = max(1e-9f, params.max_wavelength - params.min_wavelength);
    float u = clamp((wl - params.min_wavelength) / span, 0.0f, 1.0f) * float(CONT_KNOTS - 1u);
    uint k0 = min(CONT_KNOTS - 2u, uint(floor(u)));
    float f = u - float(k0);
    return mix(nk_table[base_off + k0], nk_table[base_off + k0 + 1u], f);
}

inline void eval_path_mueller_at_wl(
    float wl,
    const thread float M_det[16],
    const thread StokesBounce *bounces,
    uint n_bounces,
    constant StokesParams &params,
    device const MaterialInfo *materials,
    device const float2 *nk_table,
    thread float M_out[16]
) {
    for (int i = 0; i < 16; ++i) M_out[i] = M_det[i];
    for (uint bi = 0u; bi < n_bounces; ++bi) {
        StokesBounce b = bounces[bi];
        if ((b.flags & 8u) != 0u) {
            mueller_mul(M_out, b.R_out, M_out);
            continue;
        }
        MaterialInfo mat = materials[b.mat_id];
        if (mat.type == MAT_CONDUCTOR || mat.type == MAT_ROUGH_CONDUCTOR) {
            float2 nk = sample_nk_knot(nk_table, mat.nk_offset, wl, params);
            float M_F[16], M_step[16];
            fresnel_conductor_mueller(b.cos_i, nk.x, nk.y, M_F);
            mueller_mul(b.R_out, M_F, M_step);
            for (int i = 0; i < 16; ++i) M_step[i] *= b.weight;
            mueller_mul(M_out, M_step, M_out);
        } else if (mat.type == MAT_LAMBERT) {
            float alb = sample_nk_knot(nk_table, mat.nk_offset, wl, params).x;
            float M_dep[16];
            for (int i = 0; i < 16; ++i) M_dep[i] = 0.0f;
            M_dep[0] = alb * b.weight;
            mueller_mul(M_out, M_dep, M_out);
        } else if (mat.type == MAT_DIELECTRIC) {
            float2 ni_ne = sample_nk_knot(nk_table, mat.nk_offset, wl, params);
            bool ex = (b.flags & 1u) != 0u;
            float eta_i = ex ? ni_ne.x : ni_ne.y;
            float eta_t = ex ? ni_ne.y : ni_ne.x;
            float M_r[16], M_t[16], r_u = 0.0f;
            fresnel_dielectric_mueller(b.cos_i, eta_i, eta_t, M_r, M_t, r_u);
            float M_step[16];
            if ((b.flags & 2u) != 0u) {
                mueller_mul(b.R_out, M_r, M_step);
            } else {
                mueller_mul(b.R_out, M_t, M_step);
            }
            for (int i = 0; i < 16; ++i) M_step[i] *= b.weight;
            mueller_mul(M_out, M_step, M_out);
        } else if (mat.type == MAT_POLARISED_MIXTURE) {
            if ((b.flags & 4u) != 0u) {
                float M_dep[16];
                for (int i = 0; i < 16; ++i) M_dep[i] = 0.0f;
                M_dep[0] = b.weight;
                mueller_mul(M_out, M_dep, M_out);
            } else {
                float2 nk = sample_nk_knot(nk_table, mat.nk_offset, wl, params);
                float depol = clamp(nk_table[mat.nk_offset + CONT_KNOTS + 1u].x, 0.0f, 1.0f);
                float M_F[16], M_step[16];
                fresnel_conductor_mueller(b.cos_i, nk.x, nk.y, M_F);
                float keep = 1.0f - depol;
                for (int i = 4; i < 16; ++i) M_F[i] *= keep;
                mueller_mul(b.R_out, M_F, M_step);
                for (int i = 0; i < 16; ++i) M_step[i] *= b.weight;
                mueller_mul(M_out, M_step, M_out);
            }
        } else if (mat.type == MAT_THIN_FILM_CONDUCTOR) {
            float2 nk_sub = sample_nk_knot(nk_table, mat.nk_offset, wl, params);
            float2 nk_flm = sample_nk_knot(nk_table, mat.nk_offset + CONT_KNOTS, wl, params);
            float d_nm = nk_table[mat.nk_offset + 2u * CONT_KNOTS].x;
            float M_F[16], M_step[16];
            fresnel_thin_film_mueller(b.cos_i, wl, nk_flm.x, nk_flm.y, d_nm, nk_sub.x, nk_sub.y, M_F);
            mueller_mul(b.R_out, M_F, M_step);
            for (int i = 0; i < 16; ++i) M_step[i] *= b.weight;
            mueller_mul(M_out, M_step, M_out);
        } else if (mat.type == MAT_ANISOTROPIC_ROUGH_CONDUCTOR) {
            float2 nk = sample_nk_knot(nk_table, mat.nk_offset, wl, params);
            float depol = clamp(nk_table[mat.nk_offset + CONT_KNOTS].y, 0.0f, 1.0f);
            float M_F[16], M_step[16];
            fresnel_conductor_mueller(b.cos_i, nk.x, nk.y, M_F);
            float keep = 1.0f - depol;
            for (int i = 4; i < 16; ++i) M_F[i] *= keep;
            mueller_mul(b.R_out, M_F, M_step);
            for (int i = 0; i < 16; ++i) M_step[i] *= b.weight;
            mueller_mul(M_out, M_step, M_out);
        }
    }
}

inline void splat_gaussian_stokes(
    float4 S_det,
    float wl_center,
    float sigma,
    constant StokesParams &params,
    device float *out_row
) {
    if (S_det.x <= 0.0f && fabs(S_det.y) <= 0.0f && fabs(S_det.z) <= 0.0f && fabs(S_det.w) <= 0.0f) return;
    uint bins = params.bins;
    float inv_dw = 1.0f / params.delta_wavelength;

    if (sigma <= 0.0f) {
        if (wl_center >= params.min_wavelength && wl_center < params.max_wavelength) {
            uint b = min(bins - 1u, uint(floor((wl_center - params.min_wavelength) * inv_dw)));
            out_row[0 * bins + b] += S_det.x * inv_dw;
            out_row[1 * bins + b] += S_det.y * inv_dw;
            out_row[2 * bins + b] += S_det.z * inv_dw;
            out_row[3 * bins + b] += S_det.w * inv_dw;
        }
        return;
    }

    float lo = wl_center - GAUSS_CUTOFF * sigma;
    float hi = wl_center + GAUSS_CUTOFF * sigma;
    if (hi < params.min_wavelength || lo > params.max_wavelength) return;

    int b0 = max(0, int(floor((lo - params.min_wavelength) * inv_dw)));
    int b1 = min(int(bins), int(ceil((hi - params.min_wavelength) * inv_dw)));
    float inv_s2 = INV_SQRT2_F / sigma;
    float wl_lo = params.min_wavelength + float(b0) * params.delta_wavelength;
    float erf_lo = fast_erf((wl_lo - wl_center) * inv_s2);

    for (int b = b0; b < b1; ++b) {
        float wl_hi = params.min_wavelength + float(b + 1) * params.delta_wavelength;
        float erf_hi = fast_erf((wl_hi - wl_center) * inv_s2);
        float w = 0.5f * (erf_hi - erf_lo) * inv_dw;
        out_row[0 * bins + b] += S_det.x * w;
        out_row[1 * bins + b] += S_det.y * w;
        out_row[2 * bins + b] += S_det.z * w;
        out_row[3 * bins + b] += S_det.w * w;
        erf_lo = erf_hi;
    }
}

// ============================================================================
// 2D axisymmetric plasma triangle lookup
inline int find_plasma_tri(
    float r, float z,
    constant StokesParams &params,
    device const uint *grid_offsets,
    device const uint *grid_tris,
    device const float2 *verts_2d,
    device const packed_uint3 *tris_2d
) {
    if (r < params.mesh_r_min || r > params.mesh_r_max || z < params.mesh_z_min || z > params.mesh_z_max) {
        return -1;
    }
    uint gd = params.grid_dim;
    float ur = (r - params.mesh_r_min) / max(1e-12f, params.mesh_r_max - params.mesh_r_min);
    float uz = (z - params.mesh_z_min) / max(1e-12f, params.mesh_z_max - params.mesh_z_min);
    uint ir = min(gd - 1u, uint(max(0.0f, ur * float(gd))));
    uint iz = min(gd - 1u, uint(max(0.0f, uz * float(gd))));
    uint cell = iz * gd + ir;
    uint start = grid_offsets[cell];
    uint end   = grid_offsets[cell + 1u];

    for (uint idx = start; idx < end; ++idx) {
        uint tid = grid_tris[idx];
        uint3 t = tris_2d[tid];
        float2 p0 = verts_2d[t.x], p1 = verts_2d[t.y], p2 = verts_2d[t.z];
        float e0 = (r - p0.x) * (p1.y - p0.y) - (z - p0.y) * (p1.x - p0.x);
        float e1 = (r - p1.x) * (p2.y - p1.y) - (z - p1.y) * (p2.x - p1.x);
        float e2 = (r - p2.x) * (p0.y - p2.y) - (z - p2.y) * (p0.x - p2.x);
        if ((e0 >= 0.0f && e1 >= 0.0f && e2 >= 0.0f) || (e0 <= 0.0f && e1 <= 0.0f && e2 <= 0.0f)) {
            return int(tid);
        }
    }
    return -1;
}

inline void integrate_plasma_stokes_segment(
    float3 orig_w, float3 dir_w, float t_hit,
    float3 e1_w,
    const thread float M_det[16],
    const thread StokesBounce *bounces,
    uint n_bounces,
    constant StokesParams &params,
    device const MaterialInfo *materials,
    device const float2 *nk_table,
    device const uint *grid_offsets,
    device const uint *grid_tris,
    device const float2 *verts_2d,
    device const packed_uint3 *tris_2d,
    device const LineMeta *lines_meta,
    device const float4 *line_rad_sig,
    device const float4 *line_vel,
    device const float4 *tri_bfield,
    device const float *tri_cont,
    device const uchar *tri_flags,
    device float *out_row
) {
    if (!params.has_plasma || t_hit <= 1e-6f) return;

    // Transform ray segment & ref_axis into plasma space
    float3 o_p = float3(
        dot(params.w2p_row0.xyz, orig_w) + params.w2p_row0.w,
        dot(params.w2p_row1.xyz, orig_w) + params.w2p_row1.w,
        dot(params.w2p_row2.xyz, orig_w) + params.w2p_row2.w
    );
    float3 d_p = float3(
        dot(params.w2p_row0.xyz, dir_w),
        dot(params.w2p_row1.xyz, dir_w),
        dot(params.w2p_row2.xyz, dir_w)
    );
    float3 k_fwd_p = normalize(-d_p);
    float3 e1_p = normalize(float3(
        dot(params.w2p_row0.xyz, e1_w),
        dot(params.w2p_row1.xyz, e1_w),
        dot(params.w2p_row2.xyz, e1_w)
    ));

    // Clip to plasma bounding cylinder
    float t0 = 0.0f, t1 = t_hit;
    if (fabs(d_p.z) > 1e-12f) {
        float tz0 = (params.cyl_z_min - o_p.z) / d_p.z;
        float tz1 = (params.cyl_z_max - o_p.z) / d_p.z;
        t0 = max(t0, min(tz0, tz1));
        t1 = min(t1, max(tz0, tz1));
    } else if (o_p.z < params.cyl_z_min || o_p.z > params.cyl_z_max) {
        return;
    }
    float a = d_p.x * d_p.x + d_p.y * d_p.y;
    if (a > 1e-12f) {
        float b = 2.0f * (o_p.x * d_p.x + o_p.y * d_p.y);
        float c = o_p.x * o_p.x + o_p.y * o_p.y - params.cyl_r_out * params.cyl_r_out;
        float disc = b * b - 4.0f * a * c;
        if (disc <= 0.0f) return;
        float sq = sqrt(disc);
        t0 = max(t0, (-b - sq) / (2.0f * a));
        t1 = min(t1, (-b + sq) / (2.0f * a));
    } else if (o_p.x * o_p.x + o_p.y * o_p.y > params.cyl_r_out * params.cyl_r_out) {
        return;
    }
    if (t1 <= t0 + 1e-6f) return;

    float seg_len = t1 - t0;
    float step = max(0.005f, (params.mesh_r_max - params.mesh_r_min) / float(params.grid_dim));
    uint n_steps = max(1u, min(2048u, uint(ceil(seg_len / step))));
    float ds = seg_len / float(n_steps);
    uint n_lines = params.n_lines;

    for (uint s = 0u; s < n_steps; ++s) {
        float t_mid = t0 + (float(s) + 0.5f) * ds;
        float3 p = o_p + t_mid * d_p;
        float r = sqrt(p.x * p.x + p.y * p.y);
        int tid = find_plasma_tri(r, p.z, params, grid_offsets, grid_tris, verts_2d, tris_2d);
        if (tid < 0) continue;

        uchar flg = tri_flags[tid];
        if (flg == 0u) continue;

        // Cylindrical (R, phi, Z) -> Cartesian vector rotation at (p.x, p.y)
        float inv_r = (r > 1e-12f) ? (1.0f / r) : 0.0f;
        float cphi = p.x * inv_r;
        float sphi = p.y * inv_r;

        float3 b_vec = float3(0.0f);
        float b_magn = 0.0f;
        float cos_t = 0.0f, cos_sqr = 0.0f, sin_sqr = 1.0f;
        float c2 = 1.0f, s2 = 0.0f;

        if ((flg & TRI_FLAG_HAS_NONZERO_B) != 0u && params.has_bfield != 0u) {
            float4 bf = tri_bfield[tid];
            if (bf.w > 0.5f) {
                // Axisymmetric vector stored as (B_R, B_phi, B_Z)
                b_vec = float3(bf.x * cphi - bf.y * sphi, bf.x * sphi + bf.y * cphi, bf.z);
            } else {
                b_vec = bf.xyz;
            }
            b_magn = length(b_vec);
            if (b_magn > 1e-12f) {
                float3 b_hat = b_vec / b_magn;
                cos_t = clamp(dot(b_hat, k_fwd_p), -1.0f, 1.0f);
                cos_sqr = cos_t * cos_t;
                sin_sqr = max(0.0f, 1.0f - cos_sqr);
                float sin_t = sqrt(sin_sqr);
                float3 e_par = (sin_t > 1e-6f)
                    ? normalize(b_hat - cos_t * k_fwd_p)
                    : default_ref_axis(k_fwd_p);
                float R_src[16];
                rotation_mueller_from_axes(k_fwd_p, e_par, e1_p, R_src);
                c2 = R_src[5];
                s2 = R_src[9];
            }
        }

        if ((flg & TRI_FLAG_HAS_LINE) != 0u) {
            for (uint l = 0u; l < n_lines; ++l) {
                float4 rs = line_rad_sig[uint(tid) * n_lines + l];
                float rad = rs.x * ds;
                float sigma = rs.y;
                if (rad <= 0.0f) continue;

                float4 lv = line_vel[uint(tid) * n_lines + l];
                float3 vel = (lv.w > 0.5f)
                    ? float3(lv.x * cphi - lv.y * sphi, lv.x * sphi + lv.y * cphi, lv.z)
                    : lv.xyz;
                // Forward photon direction k_fwd_p = -obs_dir => blue-shift when vel . k_fwd_p > 0
                float dopp = 1.0f - dot(vel, k_fwd_p) * INV_SPEED_LIGHT;
                LineMeta lm = lines_meta[l];
                float wl_c = lm.wavelength * dopp;
                float M_wl[16];

                if (lm.lineshape_type == LINESHAPE_GAUSSIAN || b_magn <= 1e-12f) {
                    eval_path_mueller_at_wl(wl_c, M_det, bounces, n_bounces, params, materials, nk_table, M_wl);
                    float4 S_det = mueller_apply(M_wl, float4(rad, 0.0f, 0.0f, 0.0f));
                    splat_gaussian_stokes(S_det, wl_c, sigma, params, out_row);
                } else {
                    if (lm.zeeman_pol != ZEEMAN_SIGMA) {
                        eval_path_mueller_at_wl(wl_c, M_det, bounces, n_bounces, params, materials, nk_table, M_wl);
                        float I_pi = 0.5f * sin_sqr * rad;
                        float4 S_pi = mueller_apply(M_wl, float4(I_pi, c2 * I_pi, s2 * I_pi, 0.0f));
                        splat_gaussian_stokes(S_pi, wl_c, sigma, params, out_row);
                    }
                    if (lm.zeeman_pol != ZEEMAN_PI) {
                        float I_s = 0.25f * (1.0f + cos_sqr) * rad;
                        float Q_s = -0.25f * sin_sqr * rad;
                        float V_s = 0.5f * cos_t * rad;
                        float eps_z = lm.wavelength * ZEEMAN_COEFF * b_magn;
                        float wl_m = (lm.wavelength + lm.wavelength * eps_z / max(1e-6f, 1.0f - eps_z)) * dopp;
                        float wl_p = (lm.wavelength - lm.wavelength * eps_z / (1.0f + eps_z)) * dopp;

                        eval_path_mueller_at_wl(wl_m, M_det, bounces, n_bounces, params, materials, nk_table, M_wl);
                        float4 S_m = mueller_apply(M_wl, float4(I_s, c2 * Q_s, s2 * Q_s, -V_s));
                        eval_path_mueller_at_wl(wl_p, M_det, bounces, n_bounces, params, materials, nk_table, M_wl);
                        float4 S_p = mueller_apply(M_wl, float4(I_s, c2 * Q_s, s2 * Q_s,  V_s));
                        splat_gaussian_stokes(S_m, wl_m, sigma, params, out_row);
                        splat_gaussian_stokes(S_p, wl_p, sigma, params, out_row);
                    }
                }
            }
        }

        if ((flg & TRI_FLAG_HAS_CONT) != 0u && params.has_continuum != 0u) {
            uint bins = params.bins;
            float inv_span = float(CONT_KNOTS - 1u) / max(1e-9f, params.max_wavelength - params.min_wavelength);
            float M_wl[16];
            for (uint b = 0u; b < bins; ++b) {
                float wl = params.min_wavelength + (float(b) + 0.5f) * params.delta_wavelength;
                float u = clamp((wl - params.min_wavelength) * inv_span, 0.0f, float(CONT_KNOTS - 1u));
                uint k0 = min(CONT_KNOTS - 2u, uint(floor(u)));
                float f = u - float(k0);
                float cval = mix(tri_cont[uint(tid) * CONT_KNOTS + k0], tri_cont[uint(tid) * CONT_KNOTS + k0 + 1u], f) * ds;
                if (cval > 0.0f) {
                    eval_path_mueller_at_wl(wl, M_det, bounces, n_bounces, params, materials, nk_table, M_wl);
                    out_row[0 * bins + b] += M_wl[0]  * cval;
                    out_row[1 * bins + b] += M_wl[4]  * cval;
                    out_row[2 * bins + b] += M_wl[8]  * cval;
                    out_row[3 * bins + b] += M_wl[12] * cval;
                }
            }
        }
    }
}

inline void trace_stokes_path(
    float3 ray_origin, float3 ray_dir, uint rng,
    instance_acceleration_structure accel,
    constant StokesParams          &params,
    device const InstanceInfo      *instances,
    device const MeshInfo          *meshes,
    device const packed_float3     *verts_3d,
    device const packed_uint3      *tris_3d,
    device const packed_float3     *vnorms_3d,
    device const packed_uint3      *vnorm_tris,
    device const MaterialInfo      *materials,
    device const float2            *nk_table,
    device const uint              *grid_offsets,
    device const uint              *grid_tris,
    device const float2            *verts_2d,
    device const packed_uint3      *tris_2d,
    device const LineMeta          *lines_meta,
    device const float4            *line_rad_sig,
    device const float4            *line_vel,
    device const float4            *tri_bfield,
    device const float             *tri_cont,
    device const uchar             *tri_flags,
    device float                   *out_row
) {
    float M_det[16] = {
        params.det_m0.x, params.det_m0.y, params.det_m0.z, params.det_m0.w,
        params.det_m1.x, params.det_m1.y, params.det_m1.z, params.det_m1.w,
        params.det_m2.x, params.det_m2.y, params.det_m2.z, params.det_m2.w,
        params.det_m3.x, params.det_m3.y, params.det_m3.z, params.det_m3.w
    };
    StokesBounce bounces[MAX_STOKES_BOUNCES];
    uint n_bounces = 0u;

    float3 k_fwd0 = normalize(-ray_dir);
    float3 ref0 = params.det_ref_axis.xyz;
    float3 proj0 = ref0 - dot(ref0, k_fwd0) * k_fwd0;
    float3 cur_e1 = (dot(proj0, proj0) > 1e-12f) ? normalize(proj0) : default_ref_axis(k_fwd0);

    intersector<triangle_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.force_opacity(forced_opacity::opaque);

    uint max_d = min(params.max_depth, MAX_STOKES_BOUNCES);
    for (uint depth = 0u; depth <= max_d; ++depth) {
        float3 k_fwd = normalize(-ray_dir);
        ray r_mtl(ray_origin, ray_dir, 1e-5f, 1e9f);
        auto hit = inter.intersect(r_mtl, accel);
        float t_hit = (hit.type == intersection_type::none) ? 1e4f : hit.distance;

        integrate_plasma_stokes_segment(
            ray_origin, ray_dir, t_hit, cur_e1, M_det, bounces, n_bounces, params,
            materials, nk_table,
            grid_offsets, grid_tris, verts_2d, tris_2d,
            lines_meta, line_rad_sig, line_vel, tri_bfield, tri_cont, tri_flags,
            out_row
        );

        if (hit.type == intersection_type::none) break;

        InstanceInfo inst = instances[hit.instance_id];
        MaterialInfo mat  = materials[inst.material_id];
        if (mat.type == MAT_ABSORBING) break;

        // Evaluate surface emission BEFORE enforcing bounce depth limit (matches CPU stokes_trace.py)
        if (mat.type == MAT_UNIFORM_EMITTER) {
            uint bins = params.bins;
            float M_wl[16];
            for (uint b = 0u; b < bins; ++b) {
                float wl = params.min_wavelength + (float(b) + 0.5f) * params.delta_wavelength;
                float em = sample_nk_knot(nk_table, mat.nk_offset, wl, params).x;
                if (em != 0.0f) {
                    eval_path_mueller_at_wl(wl, M_det, bounces, n_bounces, params, materials, nk_table, M_wl);
                    out_row[0 * bins + b] += M_wl[0]  * em;
                    out_row[1 * bins + b] += M_wl[4]  * em;
                    out_row[2 * bins + b] += M_wl[8]  * em;
                    out_row[3 * bins + b] += M_wl[12] * em;
                }
            }
            break;
        }

        if (depth >= max_d || n_bounces >= MAX_STOKES_BOUNCES) break;

        MeshInfo mi = meshes[inst.mesh_id];
        uint3 tri = tris_3d[mi.tri_offset + hit.primitive_id];
        float3 v0 = verts_3d[mi.vertex_offset + tri.x];
        float3 v1 = verts_3d[mi.vertex_offset + tri.y];
        float3 v2 = verts_3d[mi.vertex_offset + tri.z];
        float3 n_loc = normalize(cross(v1 - v0, v2 - v0));
        float3 n_w = normalize(float3(
            dot(inst.nmat_row0.xyz, n_loc),
            dot(inst.nmat_row1.xyz, n_loc),
            dot(inst.nmat_row2.xyz, n_loc)
        ));
        bool exiting_geom = (dot(n_w, k_fwd) < 0.0f);
        float3 n_face = exiting_geom ? -n_w : n_w;
        float3 hit_p = ray_origin + hit.distance * ray_dir + 1e-4f * n_face;
        float3 trans_p = ray_origin + hit.distance * ray_dir - 1e-4f * n_face;

        if (mat.type == MAT_CONDUCTOR) {
            float cos_i = clamp(dot(n_face, k_fwd), 0.0f, 1.0f);
            float3 d_next = normalize(2.0f * cos_i * n_face - k_fwd);
            float3 s_vec = compute_s_axis(-d_next, n_face);
            StokesBounce b;
            b.mat_id = inst.material_id; b.flags = 0u; b.cos_i = cos_i; b.weight = 1.0f;
            rotation_mueller_from_axes(k_fwd, s_vec, cur_e1, b.R_out);
            bounces[n_bounces++] = b;
            cur_e1 = s_vec;
            ray_origin = hit_p;
            ray_dir = d_next;
        } else if (mat.type == MAT_ROUGH_CONDUCTOR) {
            float rough = mat.roughness;
            float r2 = rough * rough;
            float cos_o = dot(n_face, k_fwd);
            if (cos_o <= 1e-6f) break;
            float u1 = clamp(rand_uniform(rng), 1e-6f, 1.0f - 1e-6f);
            float u2 = rand_uniform(rng);
            float theta = atan(rough * sqrt(u1 / (1.0f - u1)));
            float phi = 2.0f * PI_F * u2;
            float st = sin(theta);
            float3 t1 = default_ref_axis(n_face);
            float3 t2 = cross(n_face, t1);
            float3 h = normalize(t1 * (st * cos(phi)) + t2 * (st * sin(phi)) + n_face * cos(theta));
            float cos_oh = dot(k_fwd, h);
            if (cos_oh <= 1e-6f) break;
            float3 d_next = normalize(2.0f * cos_oh * h - k_fwd);
            float cos_i = dot(n_face, d_next);
            if (cos_i <= 1e-6f) break;
            float cos_nh = max(1e-6f, dot(n_face, h));
            float g1o = (2.0f * cos_o) / (cos_o + sqrt(r2 + (1.0f - r2) * cos_o * cos_o));
            float g1i = (2.0f * cos_i) / (cos_i + sqrt(r2 + (1.0f - r2) * cos_i * cos_i));
            float weight = (g1o * g1i * cos_oh) / (cos_o * cos_nh);

            float3 s_vec = compute_s_axis(-d_next, h);
            StokesBounce b;
            b.mat_id = inst.material_id; b.flags = 0u; b.cos_i = cos_oh; b.weight = weight;
            rotation_mueller_from_axes(k_fwd, s_vec, cur_e1, b.R_out);
            bounces[n_bounces++] = b;
            cur_e1 = s_vec;
            ray_origin = hit_p;
            ray_dir = d_next;
        } else if (mat.type == MAT_LAMBERT) {
            float u1 = rand_uniform(rng);
            float u2 = rand_uniform(rng);
            float r_d = sqrt(u1);
            float phi = 2.0f * PI_F * u2;
            float3 t1 = default_ref_axis(n_face);
            float3 t2 = cross(n_face, t1);
            float3 d_next = normalize(t1 * (r_d * cos(phi)) + t2 * (r_d * sin(phi)) + n_face * sqrt(max(0.0f, 1.0f - u1)));
            StokesBounce b;
            b.mat_id = inst.material_id; b.flags = 0u; b.cos_i = 1.0f; b.weight = 1.0f;
            bounces[n_bounces++] = b;
            cur_e1 = default_ref_axis(-d_next);
            ray_origin = hit_p;
            ray_dir = d_next;
        } else if (mat.type == MAT_DIELECTRIC) {
            float cos_i = clamp(dot(n_face, k_fwd), 0.0f, 1.0f);
            float2 ni_ne = nk_table[mat.nk_offset + CONT_KNOTS / 2u];
            float eta_i = exiting_geom ? ni_ne.x : ni_ne.y;
            float eta_t = exiting_geom ? ni_ne.y : ni_ne.x;
            float M_refl[16], M_trans[16], r_unpol = 0.0f;
            fresnel_dielectric_mueller(cos_i, eta_i, eta_t, M_refl, M_trans, r_unpol);
            float p_refl = clamp(r_unpol, 0.0f, 1.0f);
            if (rand_uniform(rng) < p_refl) {
                float3 d_next = normalize(2.0f * cos_i * n_face - k_fwd);
                float3 s_vec = compute_s_axis(-d_next, n_face);
                StokesBounce b;
                b.mat_id = inst.material_id;
                b.flags = (exiting_geom ? 1u : 0u) | 2u;
                b.cos_i = cos_i;
                b.weight = 1.0f / max(p_refl, 1e-6f);
                rotation_mueller_from_axes(k_fwd, s_vec, cur_e1, b.R_out);
                bounces[n_bounces++] = b;
                cur_e1 = s_vec;
                ray_origin = hit_p;
                ray_dir = d_next;
            } else {
                float eta = eta_i / max(1e-6f, eta_t);
                float sin_t2 = eta * eta * max(0.0f, 1.0f - cos_i * cos_i);
                if (sin_t2 >= 1.0f) break;
                float cos_t = sqrt(1.0f - sin_t2);
                float3 d_next = normalize((-k_fwd) * eta + n_face * (eta * cos_i - cos_t));
                float3 s_vec = compute_s_axis(-d_next, n_face);
                StokesBounce b;
                b.mat_id = inst.material_id;
                b.flags = (exiting_geom ? 1u : 0u);
                b.cos_i = cos_i;
                b.weight = 1.0f / max(1.0f - p_refl, 1e-6f);
                rotation_mueller_from_axes(k_fwd, s_vec, cur_e1, b.R_out);
                bounces[n_bounces++] = b;
                cur_e1 = s_vec;
                ray_origin = trans_p;
                ray_dir = d_next;
            }
        } else if (mat.type == MAT_POLARISED_MIXTURE) {
            float2 fd = nk_table[mat.nk_offset + CONT_KNOTS];
            float ws = clamp(fd.x, 0.0f, 1.0f);
            float wd = max(0.0f, fd.y);
            float w_tot = ws + wd;
            if (w_tot <= 1e-12f) break;
            float p_spec = ws / w_tot;
            if (rand_uniform(rng) < p_spec) {
                float rough = mat.roughness;
                float cos_o = dot(n_face, k_fwd);
                if (cos_o <= 1e-6f) break;
                float3 d_next, h;
                float cos_oh, weight = 1.0f;
                if (rough <= 1e-6f) {
                    cos_oh = clamp(cos_o, 0.0f, 1.0f);
                    h = n_face;
                    d_next = normalize(2.0f * cos_oh * n_face - k_fwd);
                } else {
                    float r2 = rough * rough;
                    float u1 = clamp(rand_uniform(rng), 1e-6f, 1.0f - 1e-6f);
                    float u2 = rand_uniform(rng);
                    float theta = atan(rough * sqrt(u1 / (1.0f - u1)));
                    float phi = 2.0f * PI_F * u2;
                    float st = sin(theta);
                    float3 t1 = default_ref_axis(n_face);
                    float3 t2 = cross(n_face, t1);
                    h = normalize(t1 * (st * cos(phi)) + t2 * (st * sin(phi)) + n_face * cos(theta));
                    cos_oh = dot(k_fwd, h);
                    if (cos_oh <= 1e-6f) break;
                    d_next = normalize(2.0f * cos_oh * h - k_fwd);
                    float cos_i = dot(n_face, d_next);
                    if (cos_i <= 1e-6f) break;
                    float cos_nh = max(1e-6f, dot(n_face, h));
                    float g1o = (2.0f * cos_o) / (cos_o + sqrt(r2 + (1.0f - r2) * cos_o * cos_o));
                    float g1i = (2.0f * cos_i) / (cos_i + sqrt(r2 + (1.0f - r2) * cos_i * cos_i));
                    weight = (g1o * g1i * cos_oh) / (cos_o * cos_nh);
                }
                float3 s_vec = compute_s_axis(-d_next, h);
                StokesBounce b;
                b.mat_id = inst.material_id; b.flags = 2u; b.cos_i = cos_oh; b.weight = w_tot * weight;
                rotation_mueller_from_axes(k_fwd, s_vec, cur_e1, b.R_out);
                bounces[n_bounces++] = b;
                cur_e1 = s_vec;
                ray_origin = hit_p;
                ray_dir = d_next;
            } else {
                float u1 = rand_uniform(rng), u2 = rand_uniform(rng);
                float r_d = sqrt(u1), phi = 2.0f * PI_F * u2;
                float3 t1 = default_ref_axis(n_face);
                float3 t2 = cross(n_face, t1);
                float3 d_next = normalize(t1 * (r_d * cos(phi)) + t2 * (r_d * sin(phi)) + n_face * sqrt(max(0.0f, 1.0f - u1)));
                StokesBounce b;
                b.mat_id = inst.material_id; b.flags = 4u; b.cos_i = 1.0f; b.weight = w_tot;
                bounces[n_bounces++] = b;
                cur_e1 = default_ref_axis(-d_next);
                ray_origin = hit_p;
                ray_dir = d_next;
            }
        } else if (mat.type == MAT_THIN_FILM_CONDUCTOR) {
            float rough = mat.roughness;
            float cos_o = dot(n_face, k_fwd);
            if (cos_o <= 1e-6f) break;
            float3 d_next, h;
            float cos_oh, weight = 1.0f;
            if (rough <= 1e-6f) {
                cos_oh = clamp(cos_o, 0.0f, 1.0f);
                h = n_face;
                d_next = normalize(2.0f * cos_oh * n_face - k_fwd);
            } else {
                float r2 = rough * rough;
                float u1 = clamp(rand_uniform(rng), 1e-6f, 1.0f - 1e-6f);
                float u2 = rand_uniform(rng);
                float theta = atan(rough * sqrt(u1 / (1.0f - u1)));
                float phi = 2.0f * PI_F * u2;
                float st = sin(theta);
                float3 t1 = default_ref_axis(n_face);
                float3 t2 = cross(n_face, t1);
                h = normalize(t1 * (st * cos(phi)) + t2 * (st * sin(phi)) + n_face * cos(theta));
                cos_oh = dot(k_fwd, h);
                if (cos_oh <= 1e-6f) break;
                d_next = normalize(2.0f * cos_oh * h - k_fwd);
                float cos_i = dot(n_face, d_next);
                if (cos_i <= 1e-6f) break;
                float cos_nh = max(1e-6f, dot(n_face, h));
                float g1o = (2.0f * cos_o) / (cos_o + sqrt(r2 + (1.0f - r2) * cos_o * cos_o));
                float g1i = (2.0f * cos_i) / (cos_i + sqrt(r2 + (1.0f - r2) * cos_i * cos_i));
                weight = (g1o * g1i * cos_oh) / (cos_o * cos_nh);
            }
            float3 s_vec = compute_s_axis(-d_next, h);
            StokesBounce b;
            b.mat_id = inst.material_id; b.flags = 0u; b.cos_i = cos_oh; b.weight = weight;
            rotation_mueller_from_axes(k_fwd, s_vec, cur_e1, b.R_out);
            bounces[n_bounces++] = b;
            cur_e1 = s_vec;
            ray_origin = hit_p;
            ray_dir = d_next;
        } else if (mat.type == MAT_ANISOTROPIC_ROUGH_CONDUCTOR) {
            float ax = max(1e-5f, mat.roughness);
            float2 ay_dep = nk_table[mat.nk_offset + CONT_KNOTS];
            float2 txy = nk_table[mat.nk_offset + CONT_KNOTS + 1u];
            float2 tzh = nk_table[mat.nk_offset + CONT_KNOTS + 2u];
            float ay = max(1e-5f, ay_dep.x);

            float3 t1;
            if (tzh.y > 0.5f) {
                float3 tang = float3(txy.x, txy.y, tzh.x);
                float3 proj = tang - dot(tang, n_face) * n_face;
                t1 = (dot(proj, proj) > 1e-12f) ? normalize(proj) : default_ref_axis(n_face);
            } else {
                t1 = default_ref_axis(n_face);
            }
            float3 t2 = cross(n_face, t1);

            float wo_x = dot(k_fwd, t1);
            float wo_y = dot(k_fwd, t2);
            float wo_z = dot(k_fwd, n_face);
            if (wo_z <= 1e-6f) break;

            float u1 = clamp(rand_uniform(rng), 1e-6f, 1.0f - 1e-6f);
            float u2 = rand_uniform(rng);
            float r_slope = sqrt(u1 / (1.0f - u1));
            float phi = 2.0f * PI_F * u2;
            float hx_u = ax * r_slope * cos(phi);
            float hy_u = ay * r_slope * sin(phi);
            float inv_hl = rsqrt(hx_u * hx_u + hy_u * hy_u + 1.0f);
            float hx = hx_u * inv_hl, hy = hy_u * inv_hl, hz = inv_hl;
            float3 h = normalize(t1 * hx + t2 * hy + n_face * hz);

            float cos_oh = dot(k_fwd, h);
            if (cos_oh <= 1e-6f) break;
            float3 d_next = normalize(2.0f * cos_oh * h - k_fwd);
            float wi_x = dot(d_next, t1);
            float wi_y = dot(d_next, t2);
            float wi_z = dot(d_next, n_face);
            if (wi_z <= 1e-6f) break;

            float G = smith_g1_aniso_ggx(wo_x, wo_y, wo_z, ax, ay) * smith_g1_aniso_ggx(wi_x, wi_y, wi_z, ax, ay);
            float weight = (G * cos_oh) / (wo_z * max(hz, 1e-6f));

            float3 s_vec = compute_s_axis(-d_next, h);
            StokesBounce b;
            b.mat_id = inst.material_id; b.flags = 0u; b.cos_i = cos_oh; b.weight = weight;
            rotation_mueller_from_axes(k_fwd, s_vec, cur_e1, b.R_out);
            bounces[n_bounces++] = b;
            cur_e1 = s_vec;
            ray_origin = hit_p;
            ray_dir = d_next;
        } else if (mat.type == MAT_MEASURED_MUELLER_BRDF) {
            float cos_o = dot(n_face, k_fwd);
            if (cos_o <= 1e-6f) break;
            uint base = mat.nk_offset;
            uint n_ti = uint(nk_table[base].x + 0.5f);
            uint n_to = uint(nk_table[base].y + 0.5f);
            uint n_dp = uint(nk_table[base + 1u].x + 0.5f);
            float wlobe = clamp(nk_table[base + 1u].y, 0.0f, 1.0f);
            float lrough = max(1e-4f, mat.roughness);
            uint off_ti = base + 2u;
            uint off_to = off_ti + n_ti;
            uint off_dp = off_to + n_to;
            uint off_tab = off_dp + n_dp;

            float3 t1 = default_ref_axis(n_face);
            float3 t2 = cross(n_face, t1);
            float3 d_next;
            if (rand_uniform(rng) < wlobe) {
                float u1 = clamp(rand_uniform(rng), 1e-6f, 1.0f - 1e-6f);
                float u2 = rand_uniform(rng);
                float theta = atan(lrough * sqrt(u1 / (1.0f - u1)));
                float phi = 2.0f * PI_F * u2;
                float st = sin(theta);
                float3 h = normalize(t1 * (st * cos(phi)) + t2 * (st * sin(phi)) + n_face * cos(theta));
                float cos_oh = dot(k_fwd, h);
                if (cos_oh <= 1e-6f) break;
                d_next = normalize(2.0f * cos_oh * h - k_fwd);
            } else {
                float u1 = rand_uniform(rng), u2 = rand_uniform(rng);
                float r_d = sqrt(u1), phi = 2.0f * PI_F * u2;
                d_next = normalize(t1 * (r_d * cos(phi)) + t2 * (r_d * sin(phi)) + n_face * sqrt(max(0.0f, 1.0f - u1)));
            }
            float cos_i = dot(n_face, d_next);
            if (cos_i <= 1e-6f) break;

            float3 h_sum = k_fwd + d_next;
            float h_len = length(h_sum);
            float ggx_pdf = 0.0f;
            if (h_len > 1e-6f) {
                float3 h = h_sum / h_len;
                float hz = dot(n_face, h);
                float oh = dot(k_fwd, h);
                if (hz > 0.0f && oh > 1e-6f) {
                    float r2 = lrough * lrough;
                    float den = hz * hz * (r2 - 1.0f) + 1.0f;
                    ggx_pdf = (r2 / (PI_F * den * den)) * hz / (4.0f * oh);
                }
            }
            float pdf = wlobe * ggx_pdf + (1.0f - wlobe) * (cos_i / PI_F);
            if (pdf <= 1e-12f) break;

            float ti = acos(clamp(cos_i, 0.0f, 1.0f));
            float to = acos(clamp(cos_o, 0.0f, 1.0f));
            uint i0, i1, o0, o1;
            float wi, wo;
            interp_grid_f2(nk_table, off_ti, n_ti, ti, i0, i1, wi);
            interp_grid_f2(nk_table, off_to, n_to, to, o0, o1, wo);

            float M_brdf[16];
            for (int k = 0; k < 16; ++k) M_brdf[k] = 0.0f;
            if (n_dp == 0u) {
                float m00[16], m01[16], m10[16], m11[16];
                load_mueller_cell(nk_table, off_tab, i0 * n_to + o0, m00);
                load_mueller_cell(nk_table, off_tab, i0 * n_to + o1, m01);
                load_mueller_cell(nk_table, off_tab, i1 * n_to + o0, m10);
                load_mueller_cell(nk_table, off_tab, i1 * n_to + o1, m11);
                float w00 = (1.0f - wi) * (1.0f - wo);
                float w01 = (1.0f - wi) * wo;
                float w10 = wi * (1.0f - wo);
                float w11 = wi * wo;
                for (int k = 0; k < 16; ++k) M_brdf[k] = w00 * m00[k] + w01 * m01[k] + w10 * m10[k] + w11 * m11[k];
            } else {
                float phi_i = atan2(dot(d_next, t2), dot(d_next, t1));
                float phi_o = atan2(dot(k_fwd, t2), dot(k_fwd, t1));
                float dphi = fabs(fmod(phi_o - phi_i + 3.0f * PI_F, 2.0f * PI_F) - PI_F);
                uint p0, p1;
                float wp;
                interp_grid_f2(nk_table, off_dp, n_dp, dphi, p0, p1, wp);
                uint is[2] = {i0, i1}; float wis[2] = {1.0f - wi, wi};
                uint os[2] = {o0, o1}; float wos[2] = {1.0f - wo, wo};
                uint ps[2] = {p0, p1}; float wps[2] = {1.0f - wp, wp};
                float mc[16];
                for (int a = 0; a < 2; ++a) {
                    for (int b = 0; b < 2; ++b) {
                        for (int c = 0; c < 2; ++c) {
                            float ww = wis[a] * wos[b] * wps[c];
                            if (ww <= 0.0f) continue;
                            uint cell = (is[a] * n_to + os[b]) * n_dp + ps[c];
                            load_mueller_cell(nk_table, off_tab, cell, mc);
                            for (int k = 0; k < 16; ++k) M_brdf[k] += ww * mc[k];
                        }
                    }
                }
            }

            float3 s_in = compute_s_axis(-d_next, n_face);
            float3 s_out = compute_s_axis(k_fwd, n_face);
            float R_out[16];
            rotation_mueller_from_axes(k_fwd, s_out, cur_e1, R_out);
            StokesBounce b;
            b.mat_id = inst.material_id; b.flags = 8u; b.cos_i = 1.0f; b.weight = 1.0f;
            mueller_mul(R_out, M_brdf, b.R_out);
            float scale = cos_i / pdf;
            for (int k = 0; k < 16; ++k) b.R_out[k] *= scale;
            bounces[n_bounces++] = b;
            cur_e1 = s_in;
            ray_origin = hit_p;
            ray_dir = d_next;
        } else {
            break;
        }
    }
}

kernel void render_observer0d_stokes(
    uint tid [[thread_position_in_grid]],
    instance_acceleration_structure accel     [[buffer(0)]],
    constant StokesParams          &params    [[buffer(1)]],
    device const InstanceInfo      *instances [[buffer(2)]],
    device const MeshInfo          *meshes    [[buffer(3)]],
    device const packed_float3     *verts_3d  [[buffer(4)]],
    device const packed_uint3      *tris_3d   [[buffer(5)]],
    device const packed_float3     *vnorms_3d [[buffer(6)]],
    device const packed_uint3      *vnorm_tris [[buffer(7)]],
    device const MaterialInfo      *materials [[buffer(8)]],
    device const float2            *nk_table  [[buffer(9)]],
    device const uint              *grid_offsets [[buffer(10)]],
    device const uint              *grid_tris    [[buffer(11)]],
    device const float2            *verts_2d     [[buffer(12)]],
    device const packed_uint3      *tris_2d      [[buffer(13)]],
    device const LineMeta          *lines_meta   [[buffer(14)]],
    device const float4            *line_rad_sig [[buffer(15)]],
    device const float4            *line_vel     [[buffer(16)]],
    device const float4            *tri_bfield   [[buffer(17)]],
    device const float             *tri_cont     [[buffer(18)]],
    device const uchar             *tri_flags    [[buffer(19)]],
    device float                   *out_stokes   [[buffer(20)]]
) {
    if (tid >= params.cur_samples) return;
    uint rng = (tid + params.sample_offset + 1u) * 747796405u ^ (params.seed * 2654435761u);

    float3 orig = params.obs_origin_a.xyz;
    float3 dir  = normalize(params.obs_fwd_sens.xyz);
    float ray_weight = 1.0f;
    if (params.obs_is_fibre > 0.5f) {
        float rad = params.obs_origin_a.w;
        float cos_max = params.obs_right_b.w;
        float u1 = rand_uniform(rng), u2 = rand_uniform(rng);
        float rd = rad * sqrt(u1);
        float pd = 2.0f * PI_F * u2;
        orig += params.obs_right_b.xyz * (rd * cos(pd)) + params.obs_up_c.xyz * (rd * sin(pd));
        float u3 = rand_uniform(rng), u4 = rand_uniform(rng);
        float ct = 1.0f - u3 * (1.0f - cos_max);
        float st = sqrt(max(0.0f, 1.0f - ct * ct));
        float pc = 2.0f * PI_F * u4;
        dir = normalize(params.obs_right_b.xyz * (st * cos(pc)) + params.obs_up_c.xyz * (st * sin(pc)) + params.obs_fwd_sens.xyz * ct);
        ray_weight = ct;
    }

    device float *row = out_stokes + size_t(tid) * size_t(4u * params.bins);
    for (uint i = 0u; i < 4u * params.bins; ++i) row[i] = 0.0f;

    trace_stokes_path(
        orig, dir, rng, accel, params, instances, meshes, verts_3d, tris_3d,
        vnorms_3d, vnorm_tris, materials, nk_table,
        grid_offsets, grid_tris, verts_2d, tris_2d,
        lines_meta, line_rad_sig, line_vel, tri_bfield, tri_cont, tri_flags,
        row
    );
    if (ray_weight != 1.0f) {
        for (uint i = 0u; i < 4u * params.bins; ++i) row[i] *= ray_weight;
    }
}

kernel void render_pinhole_stokes(
    uint tid [[thread_position_in_grid]],
    instance_acceleration_structure accel     [[buffer(0)]],
    constant StokesParams          &params    [[buffer(1)]],
    device const InstanceInfo      *instances [[buffer(2)]],
    device const MeshInfo          *meshes    [[buffer(3)]],
    device const packed_float3     *verts_3d  [[buffer(4)]],
    device const packed_uint3      *tris_3d   [[buffer(5)]],
    device const packed_float3     *vnorms_3d [[buffer(6)]],
    device const packed_uint3      *vnorm_tris [[buffer(7)]],
    device const MaterialInfo      *materials [[buffer(8)]],
    device const float2            *nk_table  [[buffer(9)]],
    device const uint              *grid_offsets [[buffer(10)]],
    device const uint              *grid_tris    [[buffer(11)]],
    device const float2            *verts_2d     [[buffer(12)]],
    device const packed_uint3      *tris_2d      [[buffer(13)]],
    device const LineMeta          *lines_meta   [[buffer(14)]],
    device const float4            *line_rad_sig [[buffer(15)]],
    device const float4            *line_vel     [[buffer(16)]],
    device const float4            *tri_bfield   [[buffer(17)]],
    device const float             *tri_cont     [[buffer(18)]],
    device const uchar             *tri_flags    [[buffer(19)]],
    device float                   *out_stokes   [[buffer(20)]]
) {
    uint total_px = params.nx * params.ny;
    if (tid >= total_px) return;
    uint ix = tid / params.ny;
    uint iy = tid % params.ny;
    uint rng = (tid + 1u) * 747796405u ^ ((params.seed + params.sample_offset) * 2654435761u);

    float sx = params.obs_origin_a.w;
    float sy = params.obs_right_b.w;
    float dp = params.obs_up_c.w;
    float3 orig = params.obs_origin_a.xyz;

    device float *row = out_stokes + size_t(tid) * size_t(4u * params.bins);
    for (uint i = 0u; i < 4u * params.bins; ++i) row[i] = 0.0f;

    for (uint s = 0u; s < params.cur_samples; ++s) {
        float px = sx - (float(ix) + rand_uniform(rng)) * dp;
        float py = sy - (float(iy) + rand_uniform(rng)) * dp;
        float3 dir = normalize(params.obs_right_b.xyz * px + params.obs_up_c.xyz * py + params.obs_fwd_sens.xyz);
        trace_stokes_path(
            orig, dir, rng, accel, params, instances, meshes, verts_3d, tris_3d,
            vnorms_3d, vnorm_tris, materials, nk_table,
            grid_offsets, grid_tris, verts_2d, tris_2d,
            lines_meta, line_rad_sig, line_vel, tri_bfield, tri_cont, tri_flags,
            row
        );
    }
    float inv_s = 1.0f / float(max(1u, params.cur_samples));
    for (uint i = 0u; i < 4u * params.bins; ++i) row[i] *= inv_s;
}
