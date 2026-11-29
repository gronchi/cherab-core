#include <metal_stdlib>
using namespace metal;
using namespace metal::raytracing;

constant float PI_F                = 3.14159265358979323846f;
constant float INV_SQRT2_F         = 0.70710678118654752440f;
constant float INV_SQRT2PI_F       = 0.39894228040143267794f;
constant float INV_SPEED_LIGHT     = 1.0f / 299792458.0f;
constant float ZEEMAN_COEFF        = 5.78838180123e-5f / 1239.8419738620933f;
constant float GAUSS_CUTOFF        = 5.5f;
constant float STARK_CUTOFF        = 50.0f;
constant float STARK_NORM_COEFF    = 2.641279471021934f;

constant uint MAT_ABSORBING        = 0;
constant uint MAT_ROUGH_CONDUCTOR  = 1;
constant uint MAT_CONDUCTOR        = 2;
constant uint MAT_LAMBERT          = 3;

constant uint OBS_FIBREOPTIC       = 1;
constant uint OBS_SIGHTLINE        = 2;

constant uint LINESHAPE_GAUSSIAN     = 0;
constant uint LINESHAPE_ZEEMAN       = 1;
constant uint LINESHAPE_PARAM_ZEEMAN = 2;
constant uint LINESHAPE_STARK        = 3;
constant uint LINESHAPE_BES_MSE      = 4;

constant float BES_STARK_FACTOR      = 2.77e-8f;

constant uint BEAM_FLAG_ANALYTIC_GAUSS = 1u;
constant uint BEAM_FLAG_CLAMP_ZERO     = 2u;
constant uint BEAM_FLAG_HAS_BFIELD     = 4u;

constant uint ZEEMAN_PI            = 0;
constant uint ZEEMAN_SIGMA         = 1;
constant uint ZEEMAN_NO            = 2;

constant uint CONT_KNOTS           = 32;
constant uint SHARED_SPEC_MAX_BINS = 4096;

constant uchar TRI_FLAG_HAS_LINE       = 1u;
constant uchar TRI_FLAG_HAS_AXISYM_VEL = 2u;
constant uchar TRI_FLAG_HAS_NONZERO_B  = 4u;
constant uchar TRI_FLAG_HAS_CONT       = 8u;

struct ChordGeom {
    float4 origin_rad;   // xyz = world origin,  w = fibre_radius
    float4 right_cos;    // xyz = world right,   w = fibre_cos_max
    float4 up_type;      // xyz = world up,      w = (obs_type == OBS_FIBREOPTIC ? 1.0f : 0.0f)
    float4 fwd_sens;     // xyz = world forward, w = sensitivity
};

struct SpectralParams {
    uint   cur_samples;
    uint   sample_offset;
    uint   bins;
    uint   n_chords;

    float  min_wavelength;
    float  max_wavelength;
    float  delta_wavelength;
    uint   seed;

    uint   max_depth;
    uint   extinction_min_depth;
    float  extinction_prob;
    uint   has_plasma;

    uint   n_lines;
    uint   has_continuum;
    uint   has_bfield;
    uint   grid_dim;

    float  cyl_r_out;
    float  cyl_z_min;
    float  cyl_z_max;
    uint   bgrid_dim;

    float  mesh_r_min;
    float  mesh_r_max;
    float  mesh_z_min;
    float  mesh_z_max;

    float4 w2p_row0;
    float4 w2p_row1;
    float4 w2p_row2;

    uint   n_beams;
    uint   pad_b0;
    uint   pad_b1;
    uint   pad_b2;

    // PinholeCamera geometry (used by render_pinhole_spectral; keeps buffer count <= 30)
    float4 cam_origin_sx;  // xyz = origin,  w = image_start_x
    float4 cam_right_sy;   // xyz = right,   w = image_start_y
    float4 cam_up_delta;   // xyz = up,      w = image_delta
    float4 cam_fwd_sens;   // xyz = forward, w = sensitivity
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

struct BeamMeta {
    float4 w2b_row0;
    float4 w2b_row1;
    float4 w2b_row2;
    float4 b2p_rot0;     // xyz = beam->plasma rot row 0, w = sigma0
    float4 b2p_rot1;     // xyz = beam->plasma rot row 1, w = tanxdiv
    float4 b2p_rot2;     // xyz = beam->plasma rot row 2, w = tanydiv
    float4 geom_params;  // x = length, y = clamp_sigma, z = step_size, w = speed_ms
    uint4  dims;         // x = nx, y = ny, z = nz, w = flags
    uint4  offsets_a;    // x = line_meta_off_f4, y = atten_off_f4, z = bfield_off_f4, w = n_lines
    uint4  offsets_b;    // x = n_atten, y = min_samples, z = w2p_off_f4, w = pad
};

struct BeamLineMeta {
    float wavelength;
    uint  lineshape_type; // 0=Gauss, 1=Zeeman, 2=ParamZeeman, 3=Stark, 4=BES_MSE
    uint  zeeman_pol;     // 0=pi, 1=sigma, 2=no
    float alpha;
    uint  slot0_off_f4;
    uint  slot1_off_f4;
    uint  flags;          // bit0 = slot1 is spatially constant (1 float4)
    uint  pad;
};

struct LineMeta {
    float wavelength;
    uint  lineshape_type;   // 0 = Gaussian, 1 = ZeemanTriplet, 2 = ParametrisedZeeman, 3 = StarkBroadened
    uint  zeeman_pol;       // 0 = pi, 1 = sigma, 2 = no
    float alpha;            // ParametrisedZeemanTriplet alpha (nm / T)
};

inline uint pcg_next(thread uint &state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

inline float rand_uniform(thread uint &state) {
    return float(pcg_next(state) >> 8u) * (1.0f / 16777216.0f);
}

// Exact Burley (2020) / Laine-Karras (2011) Owen-scrambled 4D Sobol QMC
constant uint SOBOL_V1[32] = {0x80000000u, 0xc0000000u, 0xa0000000u, 0xf0000000u, 0x88000000u, 0xcc000000u, 0xaa000000u, 0xff000000u, 0x80800000u, 0xc0c00000u, 0xa0a00000u, 0xf0f00000u, 0x88880000u, 0xcccc0000u, 0xaaaa0000u, 0xffff0000u, 0x80008000u, 0xc000c000u, 0xa000a000u, 0xf000f000u, 0x88008800u, 0xcc00cc00u, 0xaa00aa00u, 0xff00ff00u, 0x80808080u, 0xc0c0c0c0u, 0xa0a0a0a0u, 0xf0f0f0f0u, 0x88888888u, 0xccccccccu, 0xaaaaaaaau, 0xffffffffu};
constant uint SOBOL_V2[32] = {0x80000000u, 0xc0000000u, 0x60000000u, 0x90000000u, 0xe8000000u, 0x5c000000u, 0x8e000000u, 0xc5000000u, 0x68800000u, 0x9cc00000u, 0xee600000u, 0x55900000u, 0x80680000u, 0xc09c0000u, 0x60ee0000u, 0x90550000u, 0xe8808000u, 0x5cc0c000u, 0x8e606000u, 0xc5909000u, 0x6868e800u, 0x9c9c5c00u, 0xeeee8e00u, 0x5555c500u, 0x8000e880u, 0xc0005cc0u, 0x60008e60u, 0x9000c590u, 0xe8006868u, 0x5c009c9cu, 0x8e00eeeeu, 0xc5005555u};
constant uint SOBOL_V3[32] = {0x80000000u, 0xc0000000u, 0x20000000u, 0x50000000u, 0xf8000000u, 0x74000000u, 0xa2000000u, 0x93000000u, 0xd8800000u, 0x25400000u, 0x59e00000u, 0xe6d00000u, 0x78080000u, 0xb40c0000u, 0x82020000u, 0xc3050000u, 0x208f8000u, 0x51474000u, 0xfbea2000u, 0x75d93000u, 0xa0858800u, 0x914e5400u, 0xdbe79e00u, 0x25db6d00u, 0x58800080u, 0xe54000c0u, 0x79e00020u, 0xb6d00050u, 0x800800f8u, 0xc00c0074u, 0x200200a2u, 0x50050093u};

inline uint laine_karras_perm(uint x, uint seed) {
    x += seed;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return x;
}

inline uint owen_scramble(uint x, uint seed) {
    return reverse_bits(laine_karras_perm(reverse_bits(x), seed));
}

inline float2 sobol2_owen(uint idx, uint seed) {
    uint x0 = reverse_bits(idx);
    uint x1 = 0u;
    uint tmp = idx;
    for (uint b = 0u; tmp != 0u; ++b, tmp >>= 1u) {
        if (tmp & 1u) {
            x1 ^= SOBOL_V1[b];
        }
    }
    const float inv32 = 1.0f / 4294967296.0f;
    return float2(
        float(owen_scramble(x0, seed ^ 0x1b873593u)) * inv32,
        float(owen_scramble(x1, seed ^ 0x85ebca6bu)) * inv32
    );
}

inline float4 sobol4_owen(uint idx, uint seed) {
    uint x0 = reverse_bits(idx);
    uint x1 = 0u, x2 = 0u, x3 = 0u;
    uint tmp = idx;
    for (uint b = 0u; tmp != 0u; ++b, tmp >>= 1u) {
        if (tmp & 1u) {
            x1 ^= SOBOL_V1[b];
            x2 ^= SOBOL_V2[b];
            x3 ^= SOBOL_V3[b];
        }
    }
    const float inv32 = 1.0f / 4294967296.0f;
    return float4(
        float(owen_scramble(x0, seed ^ 0x1b873593u)) * inv32,
        float(owen_scramble(x1, seed ^ 0x85ebca6bu)) * inv32,
        float(owen_scramble(x2, seed ^ 0xc2b2ae35u)) * inv32,
        float(owen_scramble(x3, seed ^ 0x27d4eb2fu)) * inv32
    );
}

inline float fast_erfc_pos(float ax) {
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    return poly * exp(-ax * ax);
}

inline float fresnel_conductor(float ci, float n, float k) {
    float ci2 = ci * ci;
    float k0 = n * n + k * k;
    float k1 = k0 * ci2 + 1.0f;
    float k2 = 2.0f * n * ci;
    float k3 = k0 + ci2;
    return 0.5f * ((k1 - k2) / (k1 + k2) + (k3 - k2) / (k3 + k2));
}

inline float smith_g1_ggx(float vz, float r2) {
    return 2.0f * vz / (vz + sqrt(r2 + (1.0f - r2) * (vz * vz)));
}

inline void build_orthonormal_basis(float3 n, thread float3 &t, thread float3 &b) {
    float3 up = (fabs(n.z) < 0.999f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    t = normalize(cross(up, n));
    b = cross(n, t);
}

// ============================================================================
// 32-lane SIMD-cooperative Gaussian splat (bank-conflict-free & barrier-free!)
//   - Lane l exclusively owns all bins b where (b & 31) == l!
//   - High-res (dwl < 0.10 * sigma): 2-multiply exp recurrence (ZERO exp() in loop!)
//   - Coarse   (dwl >= 0.10 * sigma): exact bin-integrated erfc across 32 lanes!
//   - Writes to on-chip threadgroup SRAM (bins <= 4096) or coalesced device row!
// ============================================================================
inline void splat_gaussian_line_coop(
    float radiance,
    float center_wl,
    float sigma_wl,
    float weight_scale,
    constant SpectralParams &params,
    threadgroup float       *tg_spec,
    device float            *spec_row,
    bool                     use_shared,
    uint                     lane
) {
    if (radiance <= 0.0f || sigma_wl <= 1e-12f || weight_scale <= 0.0f) return;

    float min_wl = params.min_wavelength;
    float max_wl = params.max_wavelength;
    float dwl    = params.delta_wavelength;
    float lo_cut = center_wl - GAUSS_CUTOFF * sigma_wl;
    float hi_cut = center_wl + GAUSS_CUTOFF * sigma_wl;
    if (max_wl < lo_cut || min_wl > hi_cut) return;

    int i_start = max(0, int(floor((lo_cut - min_wl) / dwl)));
    int i_end   = min(int(params.bins), int(ceil((hi_cut - min_wl) / dwl)));
    if (i_start >= i_end) return;

    if (dwl < 0.10f * sigma_wl) {
        // Align b0 so (b0 & 31) == lane: zero bank conflicts & zero cross-lane hazards!
        int b0 = (i_start & ~31) + int(lane);
        if (b0 < i_start) b0 += 32;
        if (b0 >= i_end) return;

        float inv_sig = 1.0f / sigma_wl;
        float delta32 = 32.0f * dwl * inv_sig;
        float u0      = (min_wl + (float(b0) + 0.5f) * dwl - center_wl) * inv_sig;
        float amp     = (radiance * weight_scale * INV_SQRT2PI_F) * inv_sig;
        float g       = amp * exp(-0.5f * u0 * u0);
        float r       = exp(-delta32 * (u0 + 0.5f * delta32));
        float q       = exp(-delta32 * delta32);

        if (use_shared) {
            for (int b = b0; b < i_end; b += 32) {
                tg_spec[b] += g;
                g *= r;
                r *= q;
            }
        } else {
            for (int b = b0; b < i_end; b += 32) {
                spec_row[b] += g;
                g *= r;
                r *= q;
            }
        }
    } else {
        // Exact bin-integrated Gaussian CDF using 1 erfc per lane + simd_shuffle_down!
        // All 32 lanes iterate over aligned 32-bin chunks in lockstep so shuffle is uniform.
        float inv_s2 = INV_SQRT2_F / sigma_wl;
        float dw_s2  = dwl * inv_s2;
        float scale  = (radiance * weight_scale) / dwl;
        int chunk_start = i_start & ~31;
        for (int base = chunk_start; base < i_end; base += 32) {
            int b = base + int(lane);
            float a  = (min_wl + float(b) * dwl - center_wl) * inv_s2;
            float b1 = a + dw_s2;
            float ea = fast_erfc_pos(fabs(a));
            float eb_next = simd_shuffle_down(ea, 1u);
            float eb = (lane == 31u) ? fast_erfc_pos(fabs(b1)) : eb_next;
            if (b >= i_start && b < i_end) {
                float frac;
                if (a >= 0.0f)       frac = 0.5f * (ea - eb);
                else if (b1 <= 0.0f) frac = 0.5f * (eb - ea);
                else                 frac = 0.5f * (2.0f - ea - eb);
                if (frac > 0.0f) {
                    if (use_shared) tg_spec[b]  += scale * frac;
                    else            spec_row[b] += scale * frac;
                }
            }
        }
    }
}

constant float STARK_GL_T[5] = {0.046910077f, 0.230765345f, 0.500000000f, 0.769234655f, 0.953089923f};
constant float STARK_GL_W[5] = {0.118463443f, 0.239314335f, 0.284444444f, 0.239314335f, 0.118463443f};

// 32-lane SIMD-cooperative Lomanowski (2015) modified-Lorentzian Stark splat:
//   L(x) = ((0.5*fwhm)^1.5 / STARK_NORM_COEFF) / (|x - x0|^2.5 + (0.5*fwhm)^2.5), |x-x0| <= 50*fwhm
inline void splat_stark_lorentzian_coop(
    float radiance, float center_wl, float fwhm_wl, float weight_scale,
    constant SpectralParams &params,
    threadgroup float *tg_spec,
    device float      *spec_row,
    bool               use_shared,
    uint               lane
) {
    if (radiance <= 0.0f || fwhm_wl <= 0.0f || weight_scale <= 0.0f) return;

    float min_wl = params.min_wavelength;
    float max_wl = params.max_wavelength;
    float dwl    = params.delta_wavelength;

    float lo_cut = center_wl - STARK_CUTOFF * fwhm_wl;
    float hi_cut = center_wl + STARK_CUTOFF * fwhm_wl;
    if (max_wl < lo_cut || min_wl > hi_cut) return;

    int i_start = max(0, int(floor((lo_cut - min_wl) / dwl)));
    int i_end   = min(int(params.bins), int(ceil((hi_cut - min_wl) / dwl)));
    if (i_start >= i_end) return;

    int b0 = (i_start & ~31) + int(lane);
    if (b0 < i_start) b0 += 32;
    if (b0 >= i_end) return;

    float h      = 0.5f * fwhm_wl;
    float sh     = sqrt(h);
    float h15    = h * sh;
    float a_term = h * h15;
    float amp    = (radiance * weight_scale * h15) / STARK_NORM_COEFF;

    if (dwl < 0.08f * fwhm_wl) {
        if (use_shared) {
            for (int b = b0; b < i_end; b += 32) {
                float ax = fabs(min_wl + (float(b) + 0.5f) * dwl - center_wl);
                tg_spec[b] += amp / ((ax * ax) * sqrt(ax) + a_term);
            }
        } else {
            for (int b = b0; b < i_end; b += 32) {
                float ax = fabs(min_wl + (float(b) + 0.5f) * dwl - center_wl);
                spec_row[b] += amp / ((ax * ax) * sqrt(ax) + a_term);
            }
        }
    } else {
        // Exact 5-point Gauss-Legendre quadrature over each bin [x_lo, x_lo + dwl]
        for (int b = b0; b < i_end; b += 32) {
            float x_lo = min_wl + float(b) * dwl;
            float acc = 0.0f;
            for (int q = 0; q < 5; ++q) {
                float ax = fabs(x_lo + STARK_GL_T[q] * dwl - center_wl);
                acc += STARK_GL_W[q] / ((ax * ax) * sqrt(ax) + a_term);
            }
            if (use_shared) tg_spec[b]  += amp * acc;
            else            spec_row[b] += amp * acc;
        }
    }
}

inline void splat_component_coop(
    float comp_rad, float center_wl, float sigma, float fwhm_stark, float lorentz_w,
    bool is_stark, float w_scale,
    constant SpectralParams &params,
    threadgroup float *tg_spec,
    device float      *spec_row,
    bool               use_shared,
    uint               lane
) {
    if (!is_stark) {
        splat_gaussian_line_coop(comp_rad, center_wl, sigma, w_scale, params, tg_spec, spec_row, use_shared, lane);
    } else {
        float gw = 1.0f - lorentz_w;
        if (gw > 0.0f && sigma > 0.0f) {
            splat_gaussian_line_coop(gw * comp_rad, center_wl, sigma, w_scale, params, tg_spec, spec_row, use_shared, lane);
        }
        if (lorentz_w > 0.0f && fwhm_stark > 0.0f) {
            splat_stark_lorentzian_coop(lorentz_w * comp_rad, center_wl, fwhm_stark, w_scale, params, tg_spec, spec_row, use_shared, lane);
        }
    }
}

inline float3 eval_axisym_or_const_vec(float4 v4, float px, float py) {
    if (v4.w < 0.5f) return v4.xyz;
    float r = sqrt(px * px + py * py);
    if (r < 1e-12f) return v4.xyz;
    float inv_r = 1.0f / r;
    float cp = px * inv_r;
    float sp = py * inv_r;
    return float3(cp * v4.x - sp * v4.y, sp * v4.x + cp * v4.y, v4.z);
}

inline void barycentric_2d(
    float2 v0, float2 v1, float2 v2, float px, float py,
    thread float &alpha, thread float &beta, thread float &gamma
) {
    float x1 = v0.x - v2.x, x2 = v2.x - v1.x, x3 = px - v2.x;
    float y1 = v0.y - v2.y, y2 = v1.y - v2.y, y3 = py - v2.y;
    float det = x1 * y2 + y1 * x2;
    if (det == 0.0f) { alpha = -1.0f; beta = -1.0f; gamma = -1.0f; return; }
    float norm = 1.0f / det;
    alpha = norm * (x2 * y3 + y2 * x3);
    beta  = norm * (x1 * y3 - y1 * x3);
    gamma = 1.0f - alpha - beta;
}

inline bool intersect_cylinder(
    float3 s, float3 d, float r_out, float z_min, float z_max,
    float t_max_limit, thread float &t_enter, thread float &t_exit
) {
    float t0 = 0.0f, t1 = t_max_limit;
    if (fabs(d.z) < 1e-12f) {
        if (s.z < z_min || s.z > z_max) return false;
    } else {
        float tz0 = (z_min - s.z) / d.z;
        float tz1 = (z_max - s.z) / d.z;
        if (tz0 > tz1) { float tmp = tz0; tz0 = tz1; tz1 = tmp; }
        t0 = max(t0, tz0); t1 = min(t1, tz1);
        if (t0 >= t1) return false;
    }
    float a = d.x * d.x + d.y * d.y;
    float b = 2.0f * (s.x * d.x + s.y * d.y);
    float c = s.x * s.x + s.y * s.y - r_out * r_out;
    if (a < 1e-12f) {
        if (c > 0.0f) return false;
    } else {
        float disc = b * b - 4.0f * a * c;
        if (disc <= 0.0f) return false;
        float sq = sqrt(disc);
        float inv2a = 0.5f / a;
        t0 = max(t0, (-b - sq) * inv2a);
        t1 = min(t1, (-b + sq) * inv2a);
        if (t0 >= t1) return false;
    }
    t_enter = t0; t_exit = t1;
    return true;
}

inline float box_exit_distance(
    float px, float py, float pz, float r2,
    float dx, float dy, float dz, float ar,
    float r0, float r1, float z0, float z1
) {
    float du_z = (dz > 1e-12f) ? (z1 - pz) / dz : ((dz < -1e-12f) ? (z0 - pz) / dz : 1e30f);
    float du_r = 1e30f;
    if (ar > 1e-12f) {
        float br = px * dx + py * dy;
        float q1 = r1 * r1 - r2;
        if (q1 <= 0.0f) du_r = 0.0f;
        else {
            float sq = sqrt(max(0.0f, br * br + ar * q1));
            du_r = (br >= 0.0f) ? (q1 / (br + sq)) : ((-br + sq) / ar);
        }
        if (r0 > 0.0f && br < 0.0f) {
            float q0 = r2 - r0 * r0;
            if (q0 <= 0.0f) du_r = 0.0f;
            else {
                float disc0 = br * br - ar * q0;
                if (disc0 > 0.0f) {
                    float du_in = q0 / (-br + sqrt(disc0));
                    if (du_in < du_r) du_r = du_in;
                }
            }
        }
    }
    return max(0.0f, min(du_z, du_r));
}

inline void edge_inward_line(float2 va, float2 vb, float2 vc, thread float &nr, thread float &nz, thread float &c) {
    float2 e = vb - va;
    float2 n = float2(-e.y, e.x);
    if (dot(n, vc - va) < 0.0f) n = -n;
    n *= rsqrt(max(1e-20f, dot(n, n)));
    nr = n.x; nz = n.y; c = dot(n, va);
}

inline float intersect_edge_exit(
    float pz, float r2, float br, float ar, float dz,
    float nr, float nz, float c, float u_max
) {
    float best = 1e30f;
    if (fabs(nr) < 1e-7f) {
        float denom = nz * dz;
        if (denom < -1e-12f) {
            float u = (c - nz * pz) / denom;
            if (u >= 0.0f && u <= u_max) best = u;
        }
        return best;
    }
    float alpha = c - nz * pz, beta = -nz * dz, nr2 = nr * nr;
    float A = nr2 * ar - beta * beta;
    float B = nr2 * br - alpha * beta;
    float C = nr2 * r2 - alpha * alpha;
    float roots[2]; int n_roots = 0;
    if (fabs(A) < 1e-9f * (1.0f + fabs(B) + fabs(C))) {
        if (fabs(B) > 1e-12f) roots[n_roots++] = -C / (2.0f * B);
    } else {
        float disc = B * B - A * C;
        if (disc >= 0.0f) {
            float sq = sqrt(disc);
            float q = (B >= 0.0f) ? -(B + sq) : -(B - sq);
            roots[n_roots++] = q / A;
            if (fabs(q) > 1e-12f) roots[n_roots++] = C / q;
        }
    }
    for (int i = 0; i < n_roots; ++i) {
        float u = roots[i];
        if (u < -1e-6f || u > u_max) continue;
        float uc = max(0.0f, u);
        if (nr * (alpha + beta * uc) < -1e-4f) continue;
        float r2_u = max(1e-12f, r2 + uc * (2.0f * br + uc * ar));
        float deriv = nr * (br + ar * uc) * rsqrt(r2_u) + nz * dz;
        if (deriv < 0.0f && uc < best) best = uc;
    }
    return best;
}

inline float intersect_boundary_segment_entry(
    float pz, float r2, float br, float ar, float dz,
    float2 va, float2 vb, float nr, float nz, float c, float seg_len2, float u_max
) {
    float best = 1e30f;
    float roots[2]; int n_roots = 0;
    if (fabs(nr) < 1e-7f) {
        float denom = nz * dz;
        if (denom > 1e-12f) roots[n_roots++] = (c - nz * pz) / denom;
    } else {
        float alpha = c - nz * pz, beta = -nz * dz, nr2 = nr * nr;
        float A = nr2 * ar - beta * beta;
        float B = nr2 * br - alpha * beta;
        float C = nr2 * r2 - alpha * alpha;
        if (fabs(A) < 1e-9f * (1.0f + fabs(B) + fabs(C))) {
            if (fabs(B) > 1e-12f) roots[n_roots++] = -C / (2.0f * B);
        } else {
            float disc = B * B - A * C;
            if (disc >= 0.0f) {
                float sq = sqrt(disc);
                float q = (B >= 0.0f) ? -(B + sq) : -(B - sq);
                roots[n_roots++] = q / A;
                if (fabs(q) > 1e-12f) roots[n_roots++] = C / q;
            }
        }
    }
    float2 seg = vb - va;
    float eps_s = 1e-4f * seg_len2;
    for (int i = 0; i < n_roots; ++i) {
        float u = roots[i];
        if (u <= 1e-7f || u > u_max) continue;
        if (fabs(nr) >= 1e-7f) {
            float alpha = c - nz * pz, beta = -nz * dz;
            if (nr * (alpha + beta * u) < -1e-4f) continue;
        }
        float r2_u = max(1e-12f, r2 + u * (2.0f * br + u * ar));
        float r_u = sqrt(r2_u);
        float deriv = nr * (br + ar * u) / r_u + nz * dz;
        if (deriv <= 0.0f) continue;
        float proj = dot(float2(r_u, pz + dz * u) - va, seg);
        if (proj >= -eps_s && proj <= seg_len2 + eps_s && u < best) best = u;
    }
    return best;
}

inline int locate_point_2d(
    float r, float z,
    constant SpectralParams  &params,
    device const float2      *verts_2d,
    device const packed_int3 *tris_2d,
    device const uint        *grid_offsets,
    device const int         *grid_tris
) {
    if (r < params.mesh_r_min || r > params.mesh_r_max ||
        z < params.mesh_z_min || z > params.mesh_z_max) return -1;
    uint G = params.grid_dim;
    int ix = clamp(int((r - params.mesh_r_min) * float(G) / (params.mesh_r_max - params.mesh_r_min)), 0, int(G) - 1);
    int iy = clamp(int((z - params.mesh_z_min) * float(G) / (params.mesh_z_max - params.mesh_z_min)), 0, int(G) - 1);
    uint cell_idx = uint(iy) * G + uint(ix);
    uint g_start = grid_offsets[cell_idx];
    uint g_end   = grid_offsets[cell_idx + 1];
    float a, b, g;
    for (uint gi = g_start; gi < g_end; ++gi) {
        int cand = grid_tris[gi];
        int3 ti = int3(tris_2d[cand]);
        barycentric_2d(verts_2d[ti.x], verts_2d[ti.y], verts_2d[ti.z], r, z, a, b, g);
        if (a >= -1e-5f && b >= -1e-5f && g >= -1e-5f) return cand;
    }
    return -1;
}

inline void compute_hit_normals(
    InstanceInfo inst, MeshInfo mi, uint primitive_id, float2 bc,
    device const packed_float3 *verts_3d,
    device const packed_uint3  *tris_3d,
    device const packed_float3 *vnorms_3d,
    device const packed_uint3  *vnorm_tris,
    float3 wo, thread float3 &g_world, thread float3 &n_world
) {
    uint3 tri = uint3(tris_3d[mi.tri_offset + primitive_id]);
    float3 v0 = float3(verts_3d[mi.vertex_offset + tri.x]);
    float3 v1 = float3(verts_3d[mi.vertex_offset + tri.y]);
    float3 v2 = float3(verts_3d[mi.vertex_offset + tri.z]);
    float3 g_local = normalize(cross(v1 - v0, v2 - v0));
    float3 n_local = g_local;
    if (inst.smoothing && inst.has_vnormals) {
        uint3 ntri = uint3(vnorm_tris[mi.vnorm_tri_offset + primitive_id]);
        float3 n0 = float3(vnorms_3d[mi.vnorm_offset + ntri.x]);
        float3 n1 = float3(vnorms_3d[mi.vnorm_offset + ntri.y]);
        float3 n2 = float3(vnorms_3d[mi.vnorm_offset + ntri.z]);
        float3 interp = (1.0f - bc.x - bc.y) * n0 + bc.x * n1 + bc.y * n2;
        float ilen = length(interp);
        if (ilen > 1e-8f) n_local = interp / ilen;
    }
    g_world = normalize(float3(dot(inst.nmat_row0.xyz, g_local), dot(inst.nmat_row1.xyz, g_local), dot(inst.nmat_row2.xyz, g_local)));
    n_world = normalize(float3(dot(inst.nmat_row0.xyz, n_local), dot(inst.nmat_row1.xyz, n_local), dot(inst.nmat_row2.xyz, n_local)));
    if (dot(g_world, wo) < 0.0f) g_world = -g_world;
    if (dot(n_world, wo) < 0.0f) n_world = -n_world;
}

// ============================================================================
// 32-lane SIMD-Cooperative Analytic 2D Axisymmetric Spectral Plasma Integrator
//   - All 32 lanes follow the same ray in lockstep (ZERO warp divergence!)
//   - Lane k holds wavelength knot k of throughput (my_thr) & continuum (my_cont)
//   - Every Gaussian / Zeeman splat splits across all 32 lanes into on-chip SRAM
// ============================================================================
inline void integrate_axisymmetric_plasma_spectral_coop(
    float3 w_origin, float3 w_dir, float t_hit,
    float proj_weight,
    float                       my_thr,
    thread float               &my_cont,
    thread bool                &any_cont,
    constant SpectralParams    &params,
    device const float2        *verts_2d,
    device const packed_int3   *tris_2d,
    device const packed_int3   *nbrs_2d,
    device const uint          *grid_offsets,
    device const int           *grid_tris,
    device const float4        *bedge_p01,
    device const float4        *bedge_nc,
    device const int           *bedge_tri,
    device const uint          *bgrid_offsets,
    device const int           *bgrid_edges,
    device const LineMeta      *line_meta,
    device const float4        *line_rad_sigma,
    device const float4        *line_vel,
    device const float4        *tri_bfield,
    device const float         *tri_cont,
    device const uchar         *tri_flags,
    threadgroup float          *tg_spec,
    device float               *spec_row,
    bool                        use_shared,
    uint                        lane
) {
    float3 ps = float3(
        dot(params.w2p_row0.xyz, w_origin) + params.w2p_row0.w,
        dot(params.w2p_row1.xyz, w_origin) + params.w2p_row1.w,
        dot(params.w2p_row2.xyz, w_origin) + params.w2p_row2.w
    );
    float3 pd = float3(
        dot(params.w2p_row0.xyz, w_dir),
        dot(params.w2p_row1.xyz, w_dir),
        dot(params.w2p_row2.xyz, w_dir)
    );

    float t_enter, t_end;
    if (!intersect_cylinder(ps, pd, params.cyl_r_out, params.cyl_z_min, params.cyl_z_max, t_hit, t_enter, t_end)) {
        return;
    }
    if (t_end <= t_enter) return;

    // Observation direction matches CHERAB PlasmaMaterial (+ray.direction)
    float3 obs_dir = normalize(pd);
    float inv_span = float(CONT_KNOTS - 1u) / max(1e-9f, params.max_wavelength - params.min_wavelength);

    float bx0 = params.mesh_r_min, bx1 = params.mesh_r_max;
    float by0 = params.mesh_z_min, by1 = params.mesh_z_max;
    float bx0_sq = bx0 * bx0, bx1_sq = bx1 * bx1;

    uint BG = params.bgrid_dim;
    float b_inv_gx = float(BG) / (bx1 - bx0);
    float b_inv_gy = float(BG) / (by1 - by0);
    float b_cell_dx = (bx1 - bx0) / float(BG);
    float b_cell_dy = (by1 - by0) / float(BG);

    float ar = pd.x * pd.x + pd.y * pd.y;
    float t_cur = t_enter;

    float3 p0 = ps + t_cur * pd;
    int cur_tri = locate_point_2d(sqrt(p0.x * p0.x + p0.y * p0.y), p0.z, params, verts_2d, tris_2d, grid_offsets, grid_tris);

    for (int iter = 0; iter < 512 && t_cur < t_end - 1e-6f; ++iter) {
        float3 p = ps + t_cur * pd;
        float r2 = p.x * p.x + p.y * p.y;
        float br = p.x * pd.x + p.y * pd.y;
        float rem = t_end - t_cur;

        if (cur_tri >= 0) {
            int3 ti = int3(tris_2d[cur_tri]);
            float2 v0 = verts_2d[ti.x];
            float2 v1 = verts_2d[ti.y];
            float2 v2 = verts_2d[ti.z];

            float nr, nz, c_val;
            edge_inward_line(v1, v2, v0, nr, nz, c_val);
            float u0 = intersect_edge_exit(p.z, r2, br, ar, pd.z, nr, nz, c_val, rem);
            edge_inward_line(v2, v0, v1, nr, nz, c_val);
            float u1 = intersect_edge_exit(p.z, r2, br, ar, pd.z, nr, nz, c_val, rem);
            edge_inward_line(v0, v1, v2, nr, nz, c_val);
            float u2 = intersect_edge_exit(p.z, r2, br, ar, pd.z, nr, nz, c_val, rem);

            float u_exit = rem;
            int exit_edge = -1;
            if (u0 < u_exit) { u_exit = u0; exit_edge = 0; }
            if (u1 < u_exit) { u_exit = u1; exit_edge = 1; }
            if (u2 < u_exit) { u_exit = u2; exit_edge = 2; }

            if (u_exit > 0.0f) {
                uchar tflags = tri_flags[cur_tri];

                // 1. Continuum: all 32 lanes accumulate 32 knots in 1 coalesced instruction!
                if ((tflags & TRI_FLAG_HAS_CONT) != 0u) {
                    float cv = tri_cont[uint(cur_tri) * CONT_KNOTS + lane];
                    my_cont += (u_exit * proj_weight * my_thr) * cv;
                    any_cont = true;
                }

                // 2. Spectral lines: 1-byte bitmask replaces pre-pass loop and handles B=0 cleanly!
                if ((tflags & TRI_FLAG_HAS_LINE) != 0u) {
                    uint lbase = uint(cur_tri) * params.n_lines;
                    bool tri_has_b  = ((tflags & TRI_FLAG_HAS_NONZERO_B) != 0u);
                    bool tri_has_av = ((tflags & TRI_FLAG_HAS_AXISYM_VEL) != 0u);
                    bool need_sub = (u_exit > 0.08f) && (tri_has_b || tri_has_av);
                    uint n_sub = need_sub ? min(12u, uint(ceil(u_exit / 0.08f))) : 1u;
                    float du_sub = u_exit / float(n_sub);

                    for (uint sub = 0u; sub < n_sub; ++sub) {
                        float t_mid = t_cur + (float(sub) + 0.5f) * du_sub;
                        float3 pm = ps + t_mid * pd;

                        float3 b_vec = float3(0.0f);
                        float b_magn = 0.0f;
                        float cos_sqr = 0.0f, sin_sqr = 1.0f;
                        if (tri_has_b) {
                            b_vec = eval_axisym_or_const_vec(tri_bfield[cur_tri], pm.x, pm.y);
                            b_magn = length(b_vec);
                            if (b_magn > 1e-12f) {
                                float cdot = dot(b_vec, obs_dir) / b_magn;
                                cos_sqr = cdot * cdot;
                                sin_sqr = max(0.0f, 1.0f - cos_sqr);
                            }
                        }

                        for (uint l = 0u; l < params.n_lines; ++l) {
                            float4 rs = line_rad_sigma[lbase + l];
                            if (rs.x <= 0.0f || (rs.y <= 0.0f && rs.z <= 0.0f)) continue;

                            LineMeta lm = line_meta[l];
                            float rad        = rs.x * du_sub;
                            float sigma      = rs.y;
                            float fwhm_stark = rs.z;
                            float lorentz_w  = rs.w;
                            bool  is_stark   = (lm.lineshape_type == LINESHAPE_STARK);

                            float3 vel = eval_axisym_or_const_vec(line_vel[lbase + l], pm.x, pm.y);
                            float dopp_factor = 1.0f + dot(vel, obs_dir) * INV_SPEED_LIGHT;
                            float wl_center = lm.wavelength * dopp_factor;

                            // Interpolate 32-knot throughput across SIMD registers (all 32 lanes converged!)
                            float u_k = clamp((wl_center - params.min_wavelength) * inv_span, 0.0f, float(CONT_KNOTS - 1u));
                            uint k0 = min(uint(floor(u_k)), CONT_KNOTS - 2u);
                            float t0 = simd_shuffle(my_thr, ushort(k0));
                            float t1 = simd_shuffle(my_thr, ushort(k0 + 1u));
                            float w_scale = proj_weight * mix(t0, t1, u_k - float(k0));

                            if (lm.lineshape_type == LINESHAPE_GAUSSIAN) {
                                splat_gaussian_line_coop(rad, wl_center, sigma, w_scale, params, tg_spec, spec_row, use_shared, lane);
                            } else {
                                if (b_magn <= 1e-12f) {
                                    float r_eff = (lm.zeeman_pol == ZEEMAN_NO) ? rad : (0.5f * rad);
                                    splat_component_coop(r_eff, wl_center, sigma, fwhm_stark, lorentz_w, is_stark, w_scale, params, tg_spec, spec_row, use_shared, lane);
                                } else {
                                    if (lm.zeeman_pol != ZEEMAN_SIGMA) {
                                        splat_component_coop(0.5f * sin_sqr * rad, wl_center, sigma, fwhm_stark, lorentz_w, is_stark, w_scale, params, tg_spec, spec_row, use_shared, lane);
                                    }
                                    if (lm.zeeman_pol != ZEEMAN_PI) {
                                        float comp_rad = (0.25f * sin_sqr + 0.5f * cos_sqr) * rad;
                                        float wl_minus, wl_plus;
                                        if (lm.lineshape_type == LINESHAPE_PARAM_ZEEMAN) {
                                            float half_d = 0.5f * lm.alpha * b_magn;
                                            wl_plus  = (lm.wavelength + half_d) * dopp_factor;
                                            wl_minus = (lm.wavelength - half_d) * dopp_factor;
                                        } else {
                                            float eps_z = lm.wavelength * ZEEMAN_COEFF * b_magn;
                                            wl_minus = (lm.wavelength + lm.wavelength * eps_z / max(1e-6f, 1.0f - eps_z)) * dopp_factor;
                                            wl_plus  = (lm.wavelength - lm.wavelength * eps_z / (1.0f + eps_z)) * dopp_factor;
                                        }
                                        splat_component_coop(comp_rad, wl_minus, sigma, fwhm_stark, lorentz_w, is_stark, w_scale, params, tg_spec, spec_row, use_shared, lane);
                                        splat_component_coop(comp_rad, wl_plus,  sigma, fwhm_stark, lorentz_w, is_stark, w_scale, params, tg_spec, spec_row, use_shared, lane);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (exit_edge < 0 || t_cur + u_exit >= t_end - 1e-6f) break;

            float t_next = t_cur + max(u_exit, 1e-6f);
            int3 nb = int3(nbrs_2d[cur_tri]);
            int next_tri = (exit_edge == 0) ? nb.x : ((exit_edge == 1) ? nb.y : nb.z);

            if (next_tri >= 0) {
                float t_probe = min(t_end, t_next + 1e-5f);
                float3 pp = ps + t_probe * pd;
                float pr = sqrt(pp.x * pp.x + pp.y * pp.y);
                int3 nti = int3(tris_2d[next_tri]);
                float ba, bb, bg;
                barycentric_2d(verts_2d[nti.x], verts_2d[nti.y], verts_2d[nti.z], pr, pp.z, ba, bb, bg);
                if (ba >= -1e-4f && bb >= -1e-4f && bg >= -1e-4f) {
                    t_cur = t_next;
                    cur_tri = next_tri;
                } else {
                    t_cur = t_probe;
                    cur_tri = locate_point_2d(pr, pp.z, params, verts_2d, tris_2d, grid_offsets, grid_tris);
                }
            } else {
                t_cur = t_next + 1e-5f;
                cur_tri = -1;
            }
        } else {
            bool jumped_to_aabb = false;
            if (p.z < by0) {
                if (pd.z <= 1e-12f) break;
                t_cur += (by0 - p.z) / pd.z + 1e-5f;
                jumped_to_aabb = true;
            } else if (p.z > by1) {
                if (pd.z >= -1e-12f) break;
                t_cur += (by1 - p.z) / pd.z + 1e-5f;
                jumped_to_aabb = true;
            } else if (bx0 > 0.0f && r2 < bx0_sq) {
                if (ar <= 1e-12f) break;
                float q = bx0_sq - r2;
                float sq = sqrt(max(0.0f, br * br + ar * q));
                float du = (br >= 0.0f) ? (q / (br + sq)) : ((-br + sq) / ar);
                t_cur += du + 1e-5f;
                jumped_to_aabb = true;
            } else if (r2 > bx1_sq) {
                if (ar <= 1e-12f || br >= 0.0f) break;
                float q = r2 - bx1_sq;
                float disc = br * br - ar * q;
                if (disc <= 0.0f) break;
                t_cur += q / (-br + sqrt(disc)) + 1e-5f;
                jumped_to_aabb = true;
            }
            if (jumped_to_aabb) {
                if (t_cur >= t_end - 1e-6f) break;
                float3 pj = ps + t_cur * pd;
                cur_tri = locate_point_2d(sqrt(pj.x * pj.x + pj.y * pj.y), pj.z, params, verts_2d, tris_2d, grid_offsets, grid_tris);
                continue;
            }

            float r = sqrt(r2);
            int ix = clamp(int((r - bx0) * b_inv_gx), 0, int(BG) - 1);
            int iy = clamp(int((p.z - by0) * b_inv_gy), 0, int(BG) - 1);

            float r0 = bx0 + float(ix) * b_cell_dx;
            float r1 = r0 + b_cell_dx;
            float z0 = by0 + float(iy) * b_cell_dy;
            float z1 = z0 + b_cell_dy;

            float u_cell = min(rem, box_exit_distance(p.x, p.y, p.z, r2, pd.x, pd.y, pd.z, ar, r0, r1, z0, z1));

            uint bcell = uint(iy) * BG + uint(ix);
            uint b_start = bgrid_offsets[bcell];
            uint b_end   = bgrid_offsets[bcell + 1];

            if (b_start < b_end) {
                float best_u = u_cell + 5e-5f;
                int best_tri = -1;
                for (uint bi = b_start; bi < b_end; ++bi) {
                    int eid = bgrid_edges[bi];
                    float4 p01 = bedge_p01[eid];
                    float4 nc  = bedge_nc[eid];
                    float u_in = intersect_boundary_segment_entry(
                        p.z, r2, br, ar, pd.z,
                        p01.xy, p01.zw, nc.x, nc.y, nc.z, nc.w, best_u
                    );
                    if (u_in < best_u) { best_u = u_in; best_tri = bedge_tri[eid]; }
                }
                if (best_tri >= 0 && best_u <= rem) {
                    t_cur += best_u;
                    cur_tri = best_tri;
                    continue;
                }
            }
            t_cur += max(u_cell + 2e-5f, 2e-5f);
            if (t_cur < t_end - 1e-6f) {
                float3 pn = ps + t_cur * pd;
                cur_tri = locate_point_2d(sqrt(pn.x * pn.x + pn.y * pn.y), pn.z, params, verts_2d, tris_2d, grid_offsets, grid_tris);
            }
        }
    }
}

// ============================================================================
// 32-lane SIMD-Cooperative 3D Neutral Beam / CXRS / BES-MSE Volume Integrator
//   - Supports multiple overlapping 3D Beam volumes (full/half/third energy)
//   - Exact analytic transverse Gaussian + 1D axial attenuation LUT for SingleRayAttenuator
//   - Exact trilinear 3D frustum grid for plasma CX/BES coefficients, B-field, velocity
//   - Supports BeamCXLine (Gaussian, Zeeman, ParametrisedZeeman, Stark) & BeamEmissionLine (MSE 9-line multiplet)
//   - Handles B = 0 cleanly across all lineshapes!
// ============================================================================
inline float sample_beam_atten_1d(
    device const float *atten,
    uint n_atten,
    float w
) {
    if (n_atten <= 1u) return atten[0];
    float fz = clamp(w * float(n_atten - 1u), 0.0f, float(n_atten - 1u));
    uint z0 = min(uint(fz), n_atten - 2u);
    float tz = fz - float(z0);
    return mix(atten[z0], atten[z0 + 1u], tz);
}

inline float4 sample_beam_grid_3d(
    device const float4 *grid,
    uint nx, uint ny, uint nz,
    float u, float v, float w
) {
    float fx = clamp(0.5f * (u + 1.0f) * float(nx - 1u), 0.0f, float(nx - 1u));
    float fy = clamp(0.5f * (v + 1.0f) * float(ny - 1u), 0.0f, float(ny - 1u));
    float fz = clamp(w * float(nz - 1u), 0.0f, float(nz - 1u));

    uint x0 = min(uint(fx), nx - 2u);
    uint y0 = min(uint(fy), ny - 2u);
    uint z0 = min(uint(fz), nz - 2u);
    float tx = fx - float(x0);
    float ty = fy - float(y0);
    float tz = fz - float(z0);

    uint stride_y = nx;
    uint stride_z = nx * ny;
    uint base0 = z0 * stride_z + y0 * stride_y + x0;
    uint base1 = base0 + stride_z;

    float4 c00 = mix(grid[base0],                grid[base0 + 1u],            tx);
    float4 c10 = mix(grid[base0 + stride_y],     grid[base0 + stride_y + 1u], tx);
    float4 c01 = mix(grid[base1],                grid[base1 + 1u],            tx);
    float4 c11 = mix(grid[base1 + stride_y],     grid[base1 + stride_y + 1u], tx);

    return mix(mix(c00, c10, ty), mix(c01, c11, ty), tz);
}

inline void integrate_beams_spectral_coop(
    float3 w_origin, float3 w_dir, float t_hit,
    float proj_weight,
    float my_thr,
    constant SpectralParams &params,
    device const float4     *beam_blob,
    threadgroup float       *tg_spec,
    device float            *spec_row,
    bool                     use_shared,
    uint                     lane
) {
    device const BeamMeta *beams = (device const BeamMeta *)(beam_blob);
    float inv_span = float(CONT_KNOTS - 1u) / max(1e-9f, params.max_wavelength - params.min_wavelength);

    for (uint b_idx = 0u; b_idx < params.n_beams; ++b_idx) {
        BeamMeta bm = beams[b_idx];
        uint n_lines = bm.offsets_a.w;
        if (n_lines == 0u) continue;

        // Transform world ray into beam-local space
        float3 bs = float3(
            dot(bm.w2b_row0.xyz, w_origin) + bm.w2b_row0.w,
            dot(bm.w2b_row1.xyz, w_origin) + bm.w2b_row1.w,
            dot(bm.w2b_row2.xyz, w_origin) + bm.w2b_row2.w
        );
        float3 bd = float3(
            dot(bm.w2b_row0.xyz, w_dir),
            dot(bm.w2b_row1.xyz, w_dir),
            dot(bm.w2b_row2.xyz, w_dir)
        );

        float sigma0      = bm.b2p_rot0.w;
        float tanx        = bm.b2p_rot1.w;
        float tany        = bm.b2p_rot2.w;
        float beam_len    = bm.geom_params.x;
        float clamp_sigma = bm.geom_params.y;
        float step_size   = bm.geom_params.z;
        float speed_ms    = bm.geom_params.w;

        float max_tan = max(tanx, tany);
        float r_max   = clamp_sigma * sqrt(sigma0 * sigma0 + (beam_len * max_tan) * (beam_len * max_tan));

        float t_enter, t_exit;
        if (!intersect_cylinder(bs, bd, r_max, 0.0f, beam_len, t_hit, t_enter, t_exit)) {
            continue;
        }
        float seg_len = t_exit - t_enter;
        if (seg_len <= 1e-7f) continue;

        uint nx    = bm.dims.x;
        uint ny    = bm.dims.y;
        uint nz    = bm.dims.z;
        uint flags = bm.dims.w;
        bool analytic_gauss = ((flags & BEAM_FLAG_ANALYTIC_GAUSS) != 0u);
        bool has_bfield     = ((flags & BEAM_FLAG_HAS_BFIELD) != 0u);

        uint lm_off_f4   = bm.offsets_a.x;
        uint att_off_f4  = bm.offsets_a.y;
        uint bf_off_f4   = bm.offsets_a.z;
        uint n_atten     = bm.offsets_b.x;
        uint min_samples = bm.offsets_b.y;
        uint w2p_off_f4  = bm.offsets_b.z;

        device const BeamLineMeta *blines = (device const BeamLineMeta *)(beam_blob + lm_off_f4);
        device const float *atten_ptr     = (device const float *)(beam_blob + att_off_f4);
        device const float4 *bf_grid      = beam_blob + bf_off_f4;

        float3 w2p_r0 = beam_blob[w2p_off_f4 + 0u].xyz;
        float3 w2p_r1 = beam_blob[w2p_off_f4 + 1u].xyz;
        float3 w2p_r2 = beam_blob[w2p_off_f4 + 2u].xyz;
        float3 obs_dir_p = normalize(float3(dot(w2p_r0, w_dir), dot(w2p_r1, w_dir), dot(w2p_r2, w_dir)));

        float min_step    = max(1e-4f, 0.2f * sigma0);
        float target_step = min(max(step_size, min_step), max(0.35f * sigma0, 0.005f));
        uint n_steps      = clamp(uint(ceil(seg_len / target_step)), max(min_samples, 16u), 512u);
        float dt          = seg_len / float(n_steps);
        float ds_world    = dt * length(bd);
        float clamp_sig2  = clamp_sigma * clamp_sigma;
        float inv_clamp   = 1.0f / max(1e-6f, clamp_sigma);
        float inv_len     = 1.0f / max(1e-6f, beam_len);
        float s02         = sigma0 * sigma0;

        for (uint s = 0u; s < n_steps; ++s) {
            float t_mid = t_enter + (float(s) + 0.5f) * dt;
            float3 p    = bs + t_mid * bd;
            if (p.z < 0.0f || p.z > beam_len) continue;

            float ztx = p.z * tanx;
            float zty = p.z * tany;
            float sx  = sqrt(s02 + ztx * ztx);
            float sy  = sqrt(s02 + zty * zty);
            float nx_r = p.x / sx;
            float ny_r = p.y / sy;
            float norm_r2 = nx_r * nx_r + ny_r * ny_r;
            if (norm_r2 > clamp_sig2) continue;

            float w_coord = clamp(p.z * inv_len, 0.0f, 1.0f);
            float n_beam = 1.0f;
            if (analytic_gauss) {
                float n_lin = sample_beam_atten_1d(atten_ptr, n_atten, w_coord);
                if (n_lin <= 0.0f) continue;
                n_beam = n_lin * exp(-0.5f * norm_r2) / (2.0f * PI_F * sx * sy);
                if (n_beam <= 0.0f) continue;
            }

            float u_coord = clamp(nx_r * inv_clamp, -1.0f, 1.0f);
            float v_coord = clamp(ny_r * inv_clamp, -1.0f, 1.0f);

            float3 b_vec = float3(0.0f);
            float b_magn = 0.0f;
            float cos_sqr = 0.0f, sin_sqr = 1.0f;
            if (has_bfield) {
                b_vec = sample_beam_grid_3d(bf_grid, nx, ny, nz, u_coord, v_coord, w_coord).xyz;
                b_magn = length(b_vec);
                if (b_magn > 1e-12f) {
                    float cdot = dot(b_vec, obs_dir_p) / b_magn;
                    cos_sqr = cdot * cdot;
                    sin_sqr = max(0.0f, 1.0f - cos_sqr);
                }
            }

            for (uint l = 0u; l < n_lines; ++l) {
                BeamLineMeta blm = blines[l];
                float4 s0 = sample_beam_grid_3d(beam_blob + blm.slot0_off_f4, nx, ny, nz, u_coord, v_coord, w_coord);
                float rad = s0.x * n_beam * ds_world;
                if (rad <= 0.0f || (s0.y <= 0.0f && s0.z <= 0.0f)) continue;

                float4 s1 = ((blm.flags & 1u) != 0u)
                    ? beam_blob[blm.slot1_off_f4]
                    : sample_beam_grid_3d(beam_blob + blm.slot1_off_f4, nx, ny, nz, u_coord, v_coord, w_coord);

                if (blm.lineshape_type == LINESHAPE_BES_MSE) {
                    // Exact analytic beam direction + divergence in plasma space
                    float3 bdir_loc;
                    if (p.z <= 0.0f) {
                        bdir_loc = float3(0.0f, 0.0f, 1.0f);
                    } else {
                        float ztx2 = ztx * ztx;
                        float zty2 = zty * zty;
                        bdir_loc = normalize(float3(
                            p.x * ztx2 / (s02 + ztx2),
                            p.y * zty2 / (s02 + zty2),
                            p.z
                        ));
                    }
                    float3 bdir_p = normalize(float3(
                        dot(bm.b2p_rot0.xyz, bdir_loc),
                        dot(bm.b2p_rot1.xyz, bdir_loc),
                        dot(bm.b2p_rot2.xyz, bdir_loc)
                    ));
                    float3 v_beam_p = bdir_p * speed_ms;
                    float wl_center = blm.wavelength * (1.0f + dot(v_beam_p, obs_dir_p) * INV_SPEED_LIGHT);

                    float u_k = clamp((wl_center - params.min_wavelength) * inv_span, 0.0f, float(CONT_KNOTS - 1u));
                    uint k0 = min(uint(floor(u_k)), CONT_KNOTS - 2u);
                    float t0 = simd_shuffle(my_thr, ushort(k0));
                    float t1 = simd_shuffle(my_thr, ushort(k0 + 1u));
                    float w_scale = proj_weight * mix(t0, t1, u_k - float(k0));

                    float sigma = s0.y;
                    float stark_split = has_bfield ? (BES_STARK_FACTOR * length(cross(v_beam_p, b_vec))) : 0.0f;

                    if (stark_split <= 1e-12f) {
                        // B = 0 or v_beam || B: all 9 MSE components collapse identically to central_wavelength
                        splat_gaussian_line_coop(rad, wl_center, sigma, w_scale, params, tg_spec, spec_row, use_shared, lane);
                    } else {
                        float w_s1  = s1.x;
                        float w_pi2 = s1.y;
                        float w_pi3 = s1.z;
                        float w_pi4 = s1.w;
                        float w_s0  = max(0.0f, 1.0f - 2.0f * (w_s1 + w_pi2 + w_pi3 + w_pi4));

                        splat_gaussian_line_coop(rad * w_s0,  wl_center,                     sigma, w_scale, params, tg_spec, spec_row, use_shared, lane);
                        splat_gaussian_line_coop(rad * w_s1,  wl_center + stark_split,       sigma, w_scale, params, tg_spec, spec_row, use_shared, lane);
                        splat_gaussian_line_coop(rad * w_s1,  wl_center - stark_split,       sigma, w_scale, params, tg_spec, spec_row, use_shared, lane);
                        splat_gaussian_line_coop(rad * w_pi2, wl_center + 2.0f * stark_split, sigma, w_scale, params, tg_spec, spec_row, use_shared, lane);
                        splat_gaussian_line_coop(rad * w_pi2, wl_center - 2.0f * stark_split, sigma, w_scale, params, tg_spec, spec_row, use_shared, lane);
                        splat_gaussian_line_coop(rad * w_pi3, wl_center + 3.0f * stark_split, sigma, w_scale, params, tg_spec, spec_row, use_shared, lane);
                        splat_gaussian_line_coop(rad * w_pi3, wl_center - 3.0f * stark_split, sigma, w_scale, params, tg_spec, spec_row, use_shared, lane);
                        splat_gaussian_line_coop(rad * w_pi4, wl_center + 4.0f * stark_split, sigma, w_scale, params, tg_spec, spec_row, use_shared, lane);
                        splat_gaussian_line_coop(rad * w_pi4, wl_center - 4.0f * stark_split, sigma, w_scale, params, tg_spec, spec_row, use_shared, lane);
                    }
                } else {
                    float sigma      = s0.y;
                    float fwhm_stark = s0.z;
                    float lorentz_w  = s0.w;
                    bool  is_stark   = (blm.lineshape_type == LINESHAPE_STARK);

                    float dopp_factor = 1.0f + dot(s1.xyz, obs_dir_p) * INV_SPEED_LIGHT;
                    float wl_center   = blm.wavelength * dopp_factor;

                    float u_k = clamp((wl_center - params.min_wavelength) * inv_span, 0.0f, float(CONT_KNOTS - 1u));
                    uint k0 = min(uint(floor(u_k)), CONT_KNOTS - 2u);
                    float t0 = simd_shuffle(my_thr, ushort(k0));
                    float t1 = simd_shuffle(my_thr, ushort(k0 + 1u));
                    float w_scale = proj_weight * mix(t0, t1, u_k - float(k0));

                    if (blm.lineshape_type == LINESHAPE_GAUSSIAN) {
                        splat_gaussian_line_coop(rad, wl_center, sigma, w_scale, params, tg_spec, spec_row, use_shared, lane);
                    } else {
                        if (b_magn <= 1e-12f) {
                            float r_eff = (blm.zeeman_pol == ZEEMAN_NO) ? rad : (0.5f * rad);
                            splat_component_coop(r_eff, wl_center, sigma, fwhm_stark, lorentz_w, is_stark, w_scale, params, tg_spec, spec_row, use_shared, lane);
                        } else {
                            if (blm.zeeman_pol != ZEEMAN_SIGMA) {
                                splat_component_coop(0.5f * sin_sqr * rad, wl_center, sigma, fwhm_stark, lorentz_w, is_stark, w_scale, params, tg_spec, spec_row, use_shared, lane);
                            }
                            if (blm.zeeman_pol != ZEEMAN_PI) {
                                float comp_rad = (0.25f * sin_sqr + 0.5f * cos_sqr) * rad;
                                float wl_minus, wl_plus;
                                if (blm.lineshape_type == LINESHAPE_PARAM_ZEEMAN) {
                                    float half_d = 0.5f * blm.alpha * b_magn;
                                    wl_plus  = (blm.wavelength + half_d) * dopp_factor;
                                    wl_minus = (blm.wavelength - half_d) * dopp_factor;
                                } else {
                                    float eps_z = blm.wavelength * ZEEMAN_COEFF * b_magn;
                                    wl_minus = (blm.wavelength + blm.wavelength * eps_z / max(1e-6f, 1.0f - eps_z)) * dopp_factor;
                                    wl_plus  = (blm.wavelength - blm.wavelength * eps_z / (1.0f + eps_z)) * dopp_factor;
                                }
                                splat_component_coop(comp_rad, wl_minus, sigma, fwhm_stark, lorentz_w, is_stark, w_scale, params, tg_spec, spec_row, use_shared, lane);
                                splat_component_coop(comp_rad, wl_plus,  sigma, fwhm_stark, lorentz_w, is_stark, w_scale, params, tg_spec, spec_row, use_shared, lane);
                            }
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Shared 32-lane cooperative spectral path tracer (used by both Observer0D/Fan & PinholeCamera 2D)
inline void trace_spectral_ray_coop(
    float3 ray_origin, float3 ray_dir, float proj_weight,
    uint rng, size_t row_idx,
    instance_acceleration_structure accel,
    constant SpectralParams        &params,
    device const InstanceInfo      *instances,
    device const MeshInfo          *meshes,
    device const packed_float3     *verts_3d,
    device const packed_uint3      *tris_3d,
    device const packed_float3     *vnorms_3d,
    device const packed_uint3      *vnorm_tris,
    device const MaterialInfo      *materials,
    device const float2            *nk_table,
    device const float2            *verts_2d,
    device const packed_int3       *tris_2d,
    device const packed_int3       *nbrs_2d,
    device const uint              *grid_off,
    device const int               *grid_tris,
    device const float4            *bedge_p01,
    device const float4            *bedge_nc,
    device const int               *bedge_tri,
    device const uint              *bgrid_off,
    device const int               *bgrid_edges,
    device const LineMeta          *line_meta,
    device const float4            *line_rad_sig,
    device const float4            *line_vel,
    device const float4            *tri_bfield,
    device const float             *tri_cont,
    device const uchar             *tri_flags,
    device const float4            *beam_blob,
    device float                   *spec_row,
    device uint                    *out_rays,
    threadgroup float              *tg_spec,
    bool                            use_shared,
    uint                            lane
) {
    intersector<triangle_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.force_opacity(forced_opacity::opaque);

    // 1 scalar register per lane for wavelength knot `lane` (ZERO stack arrays / spills!)
    float my_thr  = 1.0f;
    float my_cont = 0.0f;
    bool any_cont = false;
    uint ray_counter = 0u;

    for (uint depth = 0u; depth <= params.max_depth; ++depth) {
        ray_counter += 1u;

        if (depth >= params.extinction_min_depth) {
            if (depth >= params.max_depth || rand_uniform(rng) < params.extinction_prob) {
                break;
            }
            my_thr *= 1.0f / (1.0f - params.extinction_prob);
        }

        // Only lane 0 queries the hardware RTU, then broadcasts to all 32 lanes!
        uint hit_wall_u = 0u;
        float t_hit = 1e6f;
        uint hit_inst = 0u, hit_prim = 0u;
        float2 hit_bc = float2(0.0f);
        if (lane == 0u) {
            ray r;
            r.origin = ray_origin;
            r.direction = ray_dir;
            r.min_distance = 1e-5f;
            r.max_distance = 1e6f;
            auto hit = inter.intersect(r, accel);
            if (hit.type == intersection_type::triangle) {
                hit_wall_u = 1u;
                t_hit      = hit.distance;
                hit_inst   = hit.instance_id;
                hit_prim   = hit.primitive_id;
                hit_bc     = hit.triangle_barycentric_coord;
            }
        }
        bool hit_wall = (simd_broadcast(hit_wall_u, 0u) != 0u);
        t_hit         = simd_broadcast(t_hit, 0u);
        hit_inst      = simd_broadcast(hit_inst, 0u);
        hit_prim      = simd_broadcast(hit_prim, 0u);
        hit_bc        = float2(simd_broadcast(hit_bc.x, 0u), simd_broadcast(hit_bc.y, 0u));

        if (params.has_plasma) {
            integrate_axisymmetric_plasma_spectral_coop(
                ray_origin, ray_dir, t_hit, proj_weight,
                my_thr, my_cont, any_cont, params,
                verts_2d, tris_2d, nbrs_2d, grid_off, grid_tris,
                bedge_p01, bedge_nc, bedge_tri, bgrid_off, bgrid_edges,
                line_meta, line_rad_sig, line_vel, tri_bfield, tri_cont, tri_flags,
                tg_spec, spec_row, use_shared, lane
            );
        }

        if (params.n_beams > 0u) {
            integrate_beams_spectral_coop(
                ray_origin, ray_dir, t_hit, proj_weight,
                my_thr, params, beam_blob,
                tg_spec, spec_row, use_shared, lane
            );
        }

        if (!hit_wall) break;

        InstanceInfo inst = instances[hit_inst];
        MaterialInfo mat  = materials[inst.material_id];
        if (mat.type == MAT_ABSORBING) break;

        float3 wo = -ray_dir;
        float3 g_world, n_world;
        compute_hit_normals(
            inst, meshes[inst.mesh_id], hit_prim, hit_bc,
            verts_3d, tris_3d, vnorms_3d, vnorm_tris, wo, g_world, n_world
        );

        float3 hit_pt = ray_origin + t_hit * ray_dir;
        ray_origin = hit_pt + max(1e-4f, 1e-5f * t_hit) * g_world;

        if (mat.type == MAT_ROUGH_CONDUCTOR) {
            float3 T, B;
            build_orthonormal_basis(n_world, T, B);
            float3 i_loc = float3(dot(wo, T), dot(wo, B), dot(wo, n_world));
            if (i_loc.z <= 1e-6f) break;

            float e1 = rand_uniform(rng), e2 = rand_uniform(rng);
            float rough = mat.roughness;
            float r2 = rough * rough;
            float theta = atan(rough * sqrt(e1 / max(1e-7f, 1.0f - e1)));
            float phi = 2.0f * PI_F * e2;
            float sin_t = sin(theta);
            float3 h_loc = float3(cos(phi) * sin_t, sin(phi) * sin_t, cos(theta));

            float idoth = dot(i_loc, h_loc);
            float3 o_loc = 2.0f * idoth * h_loc - i_loc;
            if (o_loc.z <= 1e-6f) break;

            float G = smith_g1_ggx(i_loc.z, r2) * smith_g1_ggx(o_loc.z, r2);
            float ci = fabs(dot(o_loc, h_loc));
            float geom_w = (G * ci) / max(1e-7f, i_loc.z * h_loc.z);

            float2 nk = nk_table[mat.nk_offset + lane];
            my_thr *= geom_w * fresnel_conductor(ci, nk.x, nk.y);
            ray_dir = normalize(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);

        } else if (mat.type == MAT_CONDUCTOR) {
            float ci = dot(wo, n_world);
            if (ci <= 1e-6f) break;
            float2 nk = nk_table[mat.nk_offset + lane];
            my_thr *= fresnel_conductor(ci, nk.x, nk.y);
            ray_dir = normalize(2.0f * ci * n_world - wo);

        } else if (mat.type == MAT_LAMBERT) {
            float3 T, B;
            build_orthonormal_basis(n_world, T, B);
            float e1 = rand_uniform(rng), e2 = rand_uniform(rng);
            float r_disk = sqrt(e1), phi = 2.0f * PI_F * e2;
            float3 o_loc = float3(r_disk * cos(phi), r_disk * sin(phi), sqrt(max(0.0f, 1.0f - e1)));
            float2 nk = nk_table[mat.nk_offset + lane];
            my_thr *= nk.x;
            ray_dir = normalize(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);
        }
    }

    // Coalesced final flush: combine on-chip tg_spec + 32-knot continuum -> spec_row[b]
    float inv_span = float(CONT_KNOTS - 1u) / max(1e-9f, params.max_wavelength - params.min_wavelength);
    uint n_chunks = (params.bins + 31u) >> 5u;
    bool add_cont = (params.has_continuum != 0u) && any_cont;
    for (uint chunk = 0u; chunk < n_chunks; ++chunk) {
        uint b = (chunk << 5u) + lane;
        uint bc = min(b, params.bins - 1u);
        float c_interp = 0.0f;
        if (add_cont) {
            float wl = params.min_wavelength + (float(bc) + 0.5f) * params.delta_wavelength;
            float u = clamp((wl - params.min_wavelength) * inv_span, 0.0f, float(CONT_KNOTS - 1u));
            uint k0 = min(uint(floor(u)), CONT_KNOTS - 2u);
            float c0 = simd_shuffle(my_cont, ushort(k0));
            float c1 = simd_shuffle(my_cont, ushort(k0 + 1u));
            c_interp = mix(c0, c1, u - float(k0));
        }
        if (b < params.bins) {
            float val = use_shared ? tg_spec[b] : spec_row[b];
            if (add_cont && c_interp > 0.0f) val += c_interp;
            spec_row[b] = val;
        }
    }

    if (lane == 0u) {
        out_rays[row_idx] = ray_counter;
    }
}

// ============================================================================
// KERNEL: 32-Thread SIMD-Group Cooperative Spectral Observer0D / Multi-Chord Fan
//   Dispatched as: threadgroups = (cur_samples, n_chords, 1), threadsPerTG = (32, 1, 1)
//   Coalesced AoS output: out_spectra[(chord_id * cur_samples + sample_local) * bins + b]
// ============================================================================
kernel void render_observer0d_spectral(
    instance_acceleration_structure accel          [[buffer(0)]],
    constant SpectralParams         &params        [[buffer(1)]],
    device const InstanceInfo       *instances     [[buffer(2)]],
    device const MeshInfo           *meshes        [[buffer(3)]],
    device const packed_float3      *verts_3d      [[buffer(4)]],
    device const packed_uint3       *tris_3d       [[buffer(5)]],
    device const packed_float3      *vnorms_3d     [[buffer(6)]],
    device const packed_uint3       *vnorm_tris    [[buffer(7)]],
    device const MaterialInfo       *materials     [[buffer(8)]],
    device const float2             *nk_table      [[buffer(9)]],
    device const float2             *verts_2d      [[buffer(10)]],
    device const packed_int3        *tris_2d       [[buffer(11)]],
    device const packed_int3        *nbrs_2d       [[buffer(12)]],
    device const uint               *grid_off      [[buffer(13)]],
    device const int                *grid_tris     [[buffer(14)]],
    device const float4             *bedge_p01     [[buffer(15)]],
    device const float4             *bedge_nc      [[buffer(16)]],
    device const int                *bedge_tri     [[buffer(17)]],
    device const uint               *bgrid_off     [[buffer(18)]],
    device const int                *bgrid_edges   [[buffer(19)]],
    device const LineMeta           *line_meta     [[buffer(20)]],
    device const float4             *line_rad_sig  [[buffer(21)]],
    device const float4             *line_vel      [[buffer(22)]],
    device const float4             *tri_bfield    [[buffer(23)]],
    device const float              *tri_cont      [[buffer(24)]],
    device float                    *out_spectra   [[buffer(25)]],
    device uint                     *out_rays      [[buffer(26)]],
    device const uchar              *tri_flags     [[buffer(27)]],
    device const ChordGeom          *chords        [[buffer(28)]],
    device const float4             *beam_blob     [[buffer(29)]],
    threadgroup float               *tg_spec       [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_threadgroup]]
) {
    uint sample_local = tgid.x;
    uint chord_id     = tgid.y;
    if (sample_local >= params.cur_samples || chord_id >= params.n_chords) return;

    size_t row_idx = size_t(chord_id) * size_t(params.cur_samples) + size_t(sample_local);
    bool use_shared = (params.bins <= SHARED_SPEC_MAX_BINS);
    device float *spec_row = out_spectra + row_idx * size_t(params.bins);

    if (use_shared) {
        for (uint b = lane; b < params.bins; b += 32u) tg_spec[b] = 0.0f;
    } else {
        for (uint b = lane; b < params.bins; b += 32u) spec_row[b] = 0.0f;
    }

    uint sample_id  = params.sample_offset + sample_local;
    uint chord_seed = (params.seed ^ (chord_id * 2654435761u)) | 1u;
    uint rng = (sample_id + 1u) * 1664525u ^ (chord_seed * 1013904223u) ^ 0x9e3779b9u;
    pcg_next(rng);

    ChordGeom cg = chords[chord_id];
    float3 obs_origin  = cg.origin_rad.xyz;
    float3 obs_right   = cg.right_cos.xyz;
    float3 obs_up      = cg.up_type.xyz;
    float3 obs_forward = cg.fwd_sens.xyz;

    float3 ray_origin, ray_dir;
    float proj_weight;
    if (cg.up_type.w >= 0.5f) {
        float radius  = cg.origin_rad.w;
        float cos_max = cg.right_cos.w;
        float4 q4 = sobol4_owen(sample_id, chord_seed);
        float r_disk = radius * sqrt(q4.x), phi_p = 2.0f * PI_F * q4.y;
        float cos_t = 1.0f - q4.z * (1.0f - cos_max);
        float sin_t = sqrt(max(0.0f, 1.0f - cos_t * cos_t));
        float phi_d = 2.0f * PI_F * q4.w;
        float3 ldir = float3(sin_t * cos(phi_d), sin_t * sin(phi_d), cos_t);
        ray_origin  = obs_origin + (r_disk * cos(phi_p)) * obs_right + (r_disk * sin(phi_p)) * obs_up;
        ray_dir     = normalize(ldir.x * obs_right + ldir.y * obs_up + ldir.z * obs_forward);
        proj_weight = cos_t;
    } else {
        ray_origin  = obs_origin;
        ray_dir     = normalize(obs_forward);
        proj_weight = 1.0f;
    }

    trace_spectral_ray_coop(
        ray_origin, ray_dir, proj_weight, rng, row_idx,
        accel, params, instances, meshes, verts_3d, tris_3d, vnorms_3d, vnorm_tris, materials, nk_table,
        verts_2d, tris_2d, nbrs_2d, grid_off, grid_tris, bedge_p01, bedge_nc, bedge_tri, bgrid_off, bgrid_edges,
        line_meta, line_rad_sig, line_vel, tri_bfield, tri_cont, tri_flags, beam_blob,
        spec_row, out_rays, tg_spec, use_shared, lane
    );
}

// ============================================================================
// KERNEL: 2D Imaging Spectroscopy PinholeCamera (SpectralRadiancePipeline2D)
//   Dispatched as: threadgroups = (cur_spp, cur_pixels, 1), threadsPerTG = (32, 1, 1)
//   Reuses reduce_spectra_stats with n_chords = cur_pixels in the same command buffer!
// ============================================================================
kernel void render_pinhole_spectral(
    instance_acceleration_structure accel          [[buffer(0)]],
    constant SpectralParams         &params        [[buffer(1)]],
    device const InstanceInfo       *instances     [[buffer(2)]],
    device const MeshInfo           *meshes        [[buffer(3)]],
    device const packed_float3      *verts_3d      [[buffer(4)]],
    device const packed_uint3       *tris_3d       [[buffer(5)]],
    device const packed_float3      *vnorms_3d     [[buffer(6)]],
    device const packed_uint3       *vnorm_tris    [[buffer(7)]],
    device const MaterialInfo       *materials     [[buffer(8)]],
    device const float2             *nk_table      [[buffer(9)]],
    device const float2             *verts_2d      [[buffer(10)]],
    device const packed_int3        *tris_2d       [[buffer(11)]],
    device const packed_int3        *nbrs_2d       [[buffer(12)]],
    device const uint               *grid_off      [[buffer(13)]],
    device const int                *grid_tris     [[buffer(14)]],
    device const float4             *bedge_p01     [[buffer(15)]],
    device const float4             *bedge_nc      [[buffer(16)]],
    device const int                *bedge_tri     [[buffer(17)]],
    device const uint               *bgrid_off     [[buffer(18)]],
    device const int                *bgrid_edges   [[buffer(19)]],
    device const LineMeta           *line_meta     [[buffer(20)]],
    device const float4             *line_rad_sig  [[buffer(21)]],
    device const float4             *line_vel      [[buffer(22)]],
    device const float4             *tri_bfield    [[buffer(23)]],
    device const float              *tri_cont      [[buffer(24)]],
    device float                    *out_spectra   [[buffer(25)]],
    device uint                     *out_rays      [[buffer(26)]],
    device const uchar              *tri_flags     [[buffer(27)]],
    device const uint2              *pixel_coords  [[buffer(28)]],
    device const float4             *beam_blob     [[buffer(29)]],
    threadgroup float               *tg_spec       [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_threadgroup]]
) {
    uint sample_local = tgid.x;
    uint px_local     = tgid.y;
    if (sample_local >= params.cur_samples || px_local >= params.n_chords) return;

    size_t row_idx = size_t(px_local) * size_t(params.cur_samples) + size_t(sample_local);
    bool use_shared = (params.bins <= SHARED_SPEC_MAX_BINS);
    device float *spec_row = out_spectra + row_idx * size_t(params.bins);

    if (use_shared) {
        for (uint b = lane; b < params.bins; b += 32u) tg_spec[b] = 0.0f;
    } else {
        for (uint b = lane; b < params.bins; b += 32u) spec_row[b] = 0.0f;
    }

    uint2 px = pixel_coords[px_local];
    uint sample_id = params.sample_offset + sample_local;
    uint px_seed = (px.x * 1973u + px.y * 9277u + params.seed * 26699u + 7919u) | 1u;
    uint rng = (sample_id + 1u) * 1664525u ^ (px_seed * 1013904223u) ^ 0x9e3779b9u;
    pcg_next(rng);

    float3 cam_origin  = params.cam_origin_sx.xyz;
    float  start_x     = params.cam_origin_sx.w;
    float3 cam_right   = params.cam_right_sy.xyz;
    float  start_y     = params.cam_right_sy.w;
    float3 cam_up      = params.cam_up_delta.xyz;
    float  delta       = params.cam_up_delta.w;
    float3 cam_forward = params.cam_fwd_sens.xyz;

    float2 q2 = sobol2_owen(sample_id, px_seed);
    float pixel_x = start_x - delta * (float(px.x) + 0.5f);
    float pixel_y = start_y - delta * (float(px.y) + 0.5f);
    float dx = (q2.x - 0.5f) * delta + pixel_x;
    float dy = (q2.y - 0.5f) * delta + pixel_y;
    float inv_len = rsqrt(dx * dx + dy * dy + 1.0f);
    float dz = inv_len;
    float3 local_dir = float3(dx * inv_len, dy * inv_len, dz);
    float3 ray_dir = normalize(local_dir.x * cam_right + local_dir.y * cam_up + local_dir.z * cam_forward);

    trace_spectral_ray_coop(
        cam_origin, ray_dir, dz, rng, row_idx,
        accel, params, instances, meshes, verts_3d, tris_3d, vnorms_3d, vnorm_tris, materials, nk_table,
        verts_2d, tris_2d, nbrs_2d, grid_off, grid_tris, bedge_p01, bedge_nc, bedge_tri, bgrid_off, bgrid_edges,
        line_meta, line_rad_sig, line_vel, tri_bfield, tri_cont, tri_flags, beam_blob,
        spec_row, out_rays, tg_spec, use_shared, lane
    );
}

// ============================================================================
// GPU-Side Parallel Welford + Chan Spectral Reduction Kernels (1 or N Chords!)
//   Eliminates CPU readback of [n_chords, cur_samples, bins] and single-threaded
//   CPU Welford loops; scratch_spectra stays GPU-private!
// ============================================================================
struct ReduceSpectraParams {
    uint cur_samples;
    uint bins;
    uint n_filters;
    uint n_chords;
};

kernel void reduce_spectra_stats(
    constant ReduceSpectraParams &params       [[buffer(0)]],
    device const float           *spectra      [[buffer(1)]],  // [n_chords, cur_samples, bins]
    device float                 *out_mean     [[buffer(2)]],  // [n_chords, bins]
    device float                 *out_sqrt_m2  [[buffer(3)]],  // [n_chords, bins] = sqrt(M2)
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid  [[thread_position_in_threadgroup]]
) {
    uint tx       = lid.x; // 0..31 (coalesced across 32 contiguous bins)
    uint ty       = lid.y; // 0..7  (parallel sample stride)
    uint b        = tgid.x * 32u + tx;
    uint chord_id = tgid.y;
    if (chord_id >= params.n_chords) return;

    uint cur  = params.cur_samples;
    uint bins = params.bins;
    size_t chord_spec_off = size_t(chord_id) * size_t(cur) * size_t(bins);

    float m  = 0.0f;
    float m2 = 0.0f;
    float sc = 0.0f;
    float inv_sc = 0.0f;
    uint  n  = 0u;

    if (b < bins) {
        size_t stride_s = size_t(8u) * size_t(bins);
        size_t idx = chord_spec_off + size_t(ty) * size_t(bins) + size_t(b);
        for (uint s = ty; s < cur; s += 8u) {
            float x = spectra[idx];
            idx += stride_s;
            float ax = fabs(x);
            if (ax > 0.0f) {
                if (sc == 0.0f) {
                    sc = ax;
                    inv_sc = 1.0f / ax;
                } else if (ax > 4.0f * sc) {
                    float ratio = sc / ax;
                    m  *= ratio;
                    m2 *= ratio * ratio;
                    sc = ax;
                    inv_sc = 1.0f / ax;
                }
            }
            float xs = x * inv_sc;
            n += 1u;
            float d = xs - m;
            m  += d / float(n);
            m2 += d * (xs - m);
        }
    }

    threadgroup float tg_m[8][32];
    threadgroup float tg_m2[8][32];
    threadgroup float tg_s[8][32];
    threadgroup uint  tg_n[8][32];

    tg_m[ty][tx]  = m;
    tg_m2[ty][tx] = m2;
    tg_s[ty][tx]  = sc;
    tg_n[ty][tx]  = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 4u; stride > 0u; stride >>= 1u) {
        if (ty < stride && b < bins) {
            uint na = tg_n[ty][tx];
            uint nb = tg_n[ty + stride][tx];
            if (nb > 0u) {
                if (na == 0u) {
                    tg_m[ty][tx]  = tg_m[ty + stride][tx];
                    tg_m2[ty][tx] = tg_m2[ty + stride][tx];
                    tg_s[ty][tx]  = tg_s[ty + stride][tx];
                    tg_n[ty][tx]  = nb;
                } else {
                    float sa = tg_s[ty][tx];
                    float sb = tg_s[ty + stride][tx];
                    float smax = max(sa, sb);
                    float ma = tg_m[ty][tx];
                    float mb = tg_m[ty + stride][tx];
                    float m2a = tg_m2[ty][tx];
                    float m2b = tg_m2[ty + stride][tx];
                    if (smax > 0.0f) {
                        float ra = sa / smax;
                        float rb = sb / smax;
                        ma  *= ra; m2a *= ra * ra;
                        mb  *= rb; m2b *= rb * rb;
                    }
                    float fa = float(na);
                    float fb = float(nb);
                    float nt = fa + fb;
                    float d  = mb - ma;
                    tg_m[ty][tx]  = ma + d * (fb / nt);
                    tg_m2[ty][tx] = m2a + m2b + d * d * (fa * fb / nt);
                    tg_s[ty][tx]  = smax;
                    tg_n[ty][tx]  = na + nb;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (ty == 0u && b < bins) {
        size_t out_idx = size_t(chord_id) * size_t(bins) + size_t(b);
        float s0 = tg_s[0][tx];
        out_mean[out_idx]    = tg_m[0][tx] * s0;
        out_sqrt_m2[out_idx] = sqrt(max(0.0f, tg_m2[0][tx])) * s0;
    }
}

kernel void reduce_spectra_filtered(
    constant ReduceSpectraParams &params       [[buffer(0)]],
    device const float           *spectra      [[buffer(1)]],  // [n_chords, cur_samples, bins]
    device const float           *filter_mat   [[buffer(2)]],  // [n_filters, bins]
    device const uint2           *filter_spans [[buffer(3)]],  // [n_filters] = (j0, j1)
    device float                 *out_mean     [[buffer(4)]],  // [n_chords, n_filters]
    device float                 *out_sqrt_m2  [[buffer(5)]],  // [n_chords, n_filters] = sqrt(M2)
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid  [[thread_position_in_threadgroup]]
) {
    uint c        = tgid.x;
    uint chord_id = tgid.y;
    if (c >= params.n_filters || chord_id >= params.n_chords) return;

    uint tx   = lid.x; // 0..31 (dot-product lanes)
    uint ty   = lid.y; // 0..7  (sample-stride warps)
    uint cur  = params.cur_samples;
    uint bins = params.bins;
    size_t chord_spec_off = size_t(chord_id) * size_t(cur) * size_t(bins);

    uint2 span = filter_spans[c];
    uint j0 = span.x;
    uint j1 = span.y;
    device const float *frow = filter_mat + size_t(c) * size_t(bins);

    float m  = 0.0f;
    float m2 = 0.0f;
    float sc = 0.0f;
    float inv_sc = 0.0f;
    uint  n  = 0u;

    for (uint s = ty; s < cur; s += 8u) {
        device const float *row = spectra + chord_spec_off + size_t(s) * size_t(bins);
        float partial = 0.0f;
        for (uint j = j0 + tx; j < j1; j += 32u) {
            partial += row[j] * frow[j];
        }
        float acc = simd_sum(partial);
        if (tx == 0u) {
            float ax = fabs(acc);
            if (ax > 0.0f) {
                if (sc == 0.0f) {
                    sc = ax;
                    inv_sc = 1.0f / ax;
                } else if (ax > 4.0f * sc) {
                    float ratio = sc / ax;
                    m  *= ratio;
                    m2 *= ratio * ratio;
                    sc = ax;
                    inv_sc = 1.0f / ax;
                }
            }
            float xs = acc * inv_sc;
            n += 1u;
            float d = xs - m;
            m  += d / float(n);
            m2 += d * (xs - m);
        }
    }

    threadgroup float tg_m[8];
    threadgroup float tg_m2[8];
    threadgroup float tg_s[8];
    threadgroup uint  tg_n[8];

    if (tx == 0u) {
        tg_m[ty]  = m;
        tg_m2[ty] = m2;
        tg_s[ty]  = sc;
        tg_n[ty]  = n;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 4u; stride > 0u; stride >>= 1u) {
        if (tx == 0u && ty < stride) {
            uint na = tg_n[ty];
            uint nb = tg_n[ty + stride];
            if (nb > 0u) {
                if (na == 0u) {
                    tg_m[ty]  = tg_m[ty + stride];
                    tg_m2[ty] = tg_m2[ty + stride];
                    tg_s[ty]  = tg_s[ty + stride];
                    tg_n[ty]  = nb;
                } else {
                    float sa = tg_s[ty];
                    float sb = tg_s[ty + stride];
                    float smax = max(sa, sb);
                    float ma = tg_m[ty];
                    float mb = tg_m[ty + stride];
                    float m2a = tg_m2[ty];
                    float m2b = tg_m2[ty + stride];
                    if (smax > 0.0f) {
                        float ra = sa / smax;
                        float rb = sb / smax;
                        ma  *= ra; m2a *= ra * ra;
                        mb  *= rb; m2b *= rb * rb;
                    }
                    float fa = float(na);
                    float fb = float(nb);
                    float nt = fa + fb;
                    float d  = mb - ma;
                    tg_m[ty]  = ma + d * (fb / nt);
                    tg_m2[ty] = m2a + m2b + d * d * (fa * fb / nt);
                    tg_s[ty]  = smax;
                    tg_n[ty]  = na + nb;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tx == 0u && ty == 0u) {
        size_t out_idx = size_t(chord_id) * size_t(params.n_filters) + size_t(c);
        float s0 = tg_s[0];
        out_mean[out_idx]    = tg_m[0] * s0;
        out_sqrt_m2[out_idx] = sqrt(max(0.0f, tg_m2[0])) * s0;
    }
}
