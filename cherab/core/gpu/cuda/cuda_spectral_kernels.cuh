#pragma once

#include "cuda_bvh.cuh"
#include "cuda_math.cuh"

namespace cherab_cuda {

static __constant__ float kStarkGlT[5] = {
    0.046910077f, 0.230765345f, 0.500000000f, 0.769234655f, 0.953089923f
};
static __constant__ float kStarkGlW[5] = {
    0.118463443f, 0.239314335f, 0.284444444f, 0.239314335f, 0.118463443f
};

CUDA_D inline float3 eval_axisym_or_const_vec(float4 v4, float px, float py) {
    if (v4.w < 0.5f) return f4_xyz(v4);
    float r = sqrtf(px * px + py * py);
    if (r < 1e-12f) return f4_xyz(v4);
    float inv_r = 1.0f / r;
    float cp = px * inv_r;
    float sp = py * inv_r;
    return make_f3(cp * v4.x - sp * v4.y, sp * v4.x + cp * v4.y, v4.z);
}

CUDA_D inline int locate_point_2d_spectral(
    float r, float z,
    const SpectralParams &params,
    const float2         *verts_2d,
    const int3           *tris_2d,
    const uint32_t       *grid_offsets,
    const int32_t        *grid_tris
) {
    if (r < params.mesh_r_min || r > params.mesh_r_max ||
        z < params.mesh_z_min || z > params.mesh_z_max) return -1;
    uint32_t G = params.grid_dim;
    int ix = clamp_i(int((r - params.mesh_r_min) * float(G) / (params.mesh_r_max - params.mesh_r_min)), 0, int(G) - 1);
    int iy = clamp_i(int((z - params.mesh_z_min) * float(G) / (params.mesh_z_max - params.mesh_z_min)), 0, int(G) - 1);
    uint32_t cell_idx = uint32_t(iy) * G + uint32_t(ix);
    uint32_t g_start = grid_offsets[cell_idx];
    uint32_t g_end   = grid_offsets[cell_idx + 1u];
    float a, b, g;
    for (uint32_t gi = g_start; gi < g_end; ++gi) {
        int cand = grid_tris[gi];
        int3 ti = tris_2d[cand];
        barycentric_2d(verts_2d[ti.x], verts_2d[ti.y], verts_2d[ti.z], r, z, a, b, g);
        if (a >= -1e-5f && b >= -1e-5f && g >= -1e-5f) return cand;
    }
    return -1;
}

// ============================================================================
// 32-lane warp-cooperative Gaussian splat (bank-conflict-free & barrier-free!)
// ============================================================================
CUDA_D inline void splat_gaussian_line_coop(
    float radiance,
    float center_wl,
    float sigma_wl,
    float weight_scale,
    const SpectralParams &params,
    float                *tg_spec,
    float                *spec_row,
    bool                  use_shared,
    uint32_t              lane
) {
    if (radiance <= 0.0f || sigma_wl <= 1e-12f || weight_scale <= 0.0f) return;

    float min_wl = params.min_wavelength;
    float max_wl = params.max_wavelength;
    float dwl    = params.delta_wavelength;
    float lo_cut = center_wl - GAUSS_CUTOFF * sigma_wl;
    float hi_cut = center_wl + GAUSS_CUTOFF * sigma_wl;
    if (max_wl < lo_cut || min_wl > hi_cut) return;

    int i_start = imax_i(0, int(floorf((lo_cut - min_wl) / dwl)));
    int i_end   = imin_i(int(params.bins), int(ceilf((hi_cut - min_wl) / dwl)));
    if (i_start >= i_end) return;

    if (dwl < 0.10f * sigma_wl) {
        int b0 = (i_start & ~31) + int(lane);
        if (b0 < i_start) b0 += 32;
        if (b0 >= i_end) return;

        float inv_sig = 1.0f / sigma_wl;
        float delta32 = 32.0f * dwl * inv_sig;
        float u0      = (min_wl + (float(b0) + 0.5f) * dwl - center_wl) * inv_sig;
        float amp     = (radiance * weight_scale * INV_SQRT2PI_F) * inv_sig;
        float g       = amp * expf(-0.5f * u0 * u0);
        float r       = expf(-delta32 * (u0 + 0.5f * delta32));
        float q       = expf(-delta32 * delta32);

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
        float inv_s2 = INV_SQRT2_F / sigma_wl;
        float dw_s2  = dwl * inv_s2;
        float scale  = (radiance * weight_scale) / dwl;
        int chunk_start = i_start & ~31;
        for (int base = chunk_start; base < i_end; base += 32) {
            int b = base + int(lane);
            float a  = (min_wl + float(b) * dwl - center_wl) * inv_s2;
            float b1 = a + dw_s2;
            float ea = fast_erfc_pos(fabsf(a));
            float eb_next = warp_shfl_down(ea, 1u);
            float eb = (lane == 31u) ? fast_erfc_pos(fabsf(b1)) : eb_next;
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

CUDA_D inline void splat_stark_lorentzian_coop(
    float radiance, float center_wl, float fwhm_wl, float weight_scale,
    const SpectralParams &params,
    float                *tg_spec,
    float                *spec_row,
    bool                  use_shared,
    uint32_t              lane
) {
    if (radiance <= 0.0f || fwhm_wl <= 0.0f || weight_scale <= 0.0f) return;

    float min_wl = params.min_wavelength;
    float max_wl = params.max_wavelength;
    float dwl    = params.delta_wavelength;

    float lo_cut = center_wl - STARK_CUTOFF * fwhm_wl;
    float hi_cut = center_wl + STARK_CUTOFF * fwhm_wl;
    if (max_wl < lo_cut || min_wl > hi_cut) return;

    int i_start = imax_i(0, int(floorf((lo_cut - min_wl) / dwl)));
    int i_end   = imin_i(int(params.bins), int(ceilf((hi_cut - min_wl) / dwl)));
    if (i_start >= i_end) return;

    int b0 = (i_start & ~31) + int(lane);
    if (b0 < i_start) b0 += 32;
    if (b0 >= i_end) return;

    float h      = 0.5f * fwhm_wl;
    float sh     = sqrtf(h);
    float h15    = h * sh;
    float a_term = h * h15;
    float amp    = (radiance * weight_scale * h15) / STARK_NORM_COEFF;

    if (dwl < 0.08f * fwhm_wl) {
        if (use_shared) {
            for (int b = b0; b < i_end; b += 32) {
                float ax = fabsf(min_wl + (float(b) + 0.5f) * dwl - center_wl);
                tg_spec[b] += amp / ((ax * ax) * sqrtf(ax) + a_term);
            }
        } else {
            for (int b = b0; b < i_end; b += 32) {
                float ax = fabsf(min_wl + (float(b) + 0.5f) * dwl - center_wl);
                spec_row[b] += amp / ((ax * ax) * sqrtf(ax) + a_term);
            }
        }
    } else {
        for (int b = b0; b < i_end; b += 32) {
            float x_lo = min_wl + float(b) * dwl;
            float acc = 0.0f;
            for (int q = 0; q < 5; ++q) {
                float ax = fabsf(x_lo + kStarkGlT[q] * dwl - center_wl);
                acc += kStarkGlW[q] / ((ax * ax) * sqrtf(ax) + a_term);
            }
            if (use_shared) tg_spec[b]  += amp * acc;
            else            spec_row[b] += amp * acc;
        }
    }
}

CUDA_D inline void splat_component_coop(
    float comp_rad, float center_wl, float sigma, float fwhm_stark, float lorentz_w,
    bool is_stark, float w_scale,
    const SpectralParams &params,
    float                *tg_spec,
    float                *spec_row,
    bool                  use_shared,
    uint32_t              lane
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

// ============================================================================
// 32-lane Warp-Cooperative Analytic 2D Axisymmetric Spectral Plasma Integrator
// ============================================================================
CUDA_D inline void integrate_axisymmetric_plasma_spectral_coop(
    float3 w_origin, float3 w_dir, float t_hit,
    float proj_weight,
    float                  my_thr,
    float                 &my_cont,
    bool                  &any_cont,
    const SpectralParams  &params,
    const float2          *verts_2d,
    const int3            *tris_2d,
    const int3            *nbrs_2d,
    const uint32_t        *grid_offsets,
    const int32_t         *grid_tris,
    const float4          *bedge_p01,
    const float4          *bedge_nc,
    const int32_t         *bedge_tri,
    const uint32_t        *bgrid_offsets,
    const int32_t         *bgrid_edges,
    const LineMeta        *line_meta,
    const float4          *line_rad_sigma,
    const float4          *line_vel,
    const float4          *tri_bfield,
    const float           *tri_cont,
    const uint8_t         *tri_flags,
    float                 *tg_spec,
    float                 *spec_row,
    bool                   use_shared,
    uint32_t               lane
) {
    float3 ps = make_f3(
        dot3(f4_xyz(params.w2p_row0), w_origin) + params.w2p_row0.w,
        dot3(f4_xyz(params.w2p_row1), w_origin) + params.w2p_row1.w,
        dot3(f4_xyz(params.w2p_row2), w_origin) + params.w2p_row2.w
    );
    float3 pd = make_f3(
        dot3(f4_xyz(params.w2p_row0), w_dir),
        dot3(f4_xyz(params.w2p_row1), w_dir),
        dot3(f4_xyz(params.w2p_row2), w_dir)
    );

    float t_enter, t_end;
    if (!intersect_cylinder(ps, pd, params.cyl_r_out, params.cyl_z_min, params.cyl_z_max, t_hit, t_enter, t_end)) {
        return;
    }
    if (t_end <= t_enter) return;

    float3 obs_dir = normalize3(pd);
    float inv_span = float(CONT_KNOTS - 1u) / fmax_f(1e-9f, params.max_wavelength - params.min_wavelength);

    float bx0 = params.mesh_r_min, bx1 = params.mesh_r_max;
    float by0 = params.mesh_z_min, by1 = params.mesh_z_max;
    float bx0_sq = bx0 * bx0, bx1_sq = bx1 * bx1;

    uint32_t BG = params.bgrid_dim;
    float b_inv_gx = float(BG) / (bx1 - bx0);
    float b_inv_gy = float(BG) / (by1 - by0);
    float b_cell_dx = (bx1 - bx0) / float(BG);
    float b_cell_dy = (by1 - by0) / float(BG);

    float ar = pd.x * pd.x + pd.y * pd.y;
    float t_cur = t_enter;

    float3 p0 = ps + t_cur * pd;
    int cur_tri = locate_point_2d_spectral(sqrtf(p0.x * p0.x + p0.y * p0.y), p0.z, params, verts_2d, tris_2d, grid_offsets, grid_tris);

    for (int iter = 0; iter < 512 && t_cur < t_end - 1e-6f; ++iter) {
        float3 p = ps + t_cur * pd;
        float r2 = p.x * p.x + p.y * p.y;
        float br = p.x * pd.x + p.y * pd.y;
        float rem = t_end - t_cur;

        if (cur_tri >= 0) {
            int3 ti = tris_2d[cur_tri];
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
                uint8_t tflags = tri_flags[cur_tri];

                if ((tflags & TRI_FLAG_HAS_CONT) != 0u) {
                    float cv = tri_cont[uint32_t(cur_tri) * CONT_KNOTS + lane];
                    my_cont += (u_exit * proj_weight * my_thr) * cv;
                    any_cont = true;
                }

                if ((tflags & TRI_FLAG_HAS_LINE) != 0u) {
                    uint32_t lbase = uint32_t(cur_tri) * params.n_lines;
                    bool tri_has_b  = ((tflags & TRI_FLAG_HAS_NONZERO_B) != 0u);
                    bool tri_has_av = ((tflags & TRI_FLAG_HAS_AXISYM_VEL) != 0u);
                    bool need_sub = (u_exit > 0.08f) && (tri_has_b || tri_has_av);
                    uint32_t n_sub = need_sub ? umin_u(12u, uint32_t(ceilf(u_exit / 0.08f))) : 1u;
                    float du_sub = u_exit / float(n_sub);

                    for (uint32_t sub = 0u; sub < n_sub; ++sub) {
                        float t_mid = t_cur + (float(sub) + 0.5f) * du_sub;
                        float3 pm = ps + t_mid * pd;

                        float3 b_vec = make_f3(0.0f);
                        float b_magn = 0.0f;
                        float cos_sqr = 0.0f, sin_sqr = 1.0f;
                        if (tri_has_b) {
                            b_vec = eval_axisym_or_const_vec(tri_bfield[cur_tri], pm.x, pm.y);
                            b_magn = length3(b_vec);
                            if (b_magn > 1e-12f) {
                                float cdot = dot3(b_vec, obs_dir) / b_magn;
                                cos_sqr = cdot * cdot;
                                sin_sqr = fmax_f(0.0f, 1.0f - cos_sqr);
                            }
                        }

                        for (uint32_t l = 0u; l < params.n_lines; ++l) {
                            float4 rs = line_rad_sigma[lbase + l];
                            if (rs.x <= 0.0f || (rs.y <= 0.0f && rs.z <= 0.0f)) continue;

                            LineMeta lm = line_meta[l];
                            float rad        = rs.x * du_sub;
                            float sigma      = rs.y;
                            float fwhm_stark = rs.z;
                            float lorentz_w  = rs.w;
                            bool  is_stark   = (lm.lineshape_type == LINESHAPE_STARK);

                            float3 vel = eval_axisym_or_const_vec(line_vel[lbase + l], pm.x, pm.y);
                            float dopp_factor = 1.0f + dot3(vel, obs_dir) * INV_SPEED_LIGHT;
                            float wl_center = lm.wavelength * dopp_factor;

                            float u_k = clamp_f((wl_center - params.min_wavelength) * inv_span, 0.0f, float(CONT_KNOTS - 1u));
                            uint32_t k0 = umin_u(uint32_t(floorf(u_k)), CONT_KNOTS - 2u);
                            float t0 = warp_shfl(my_thr, int(k0));
                            float t1 = warp_shfl(my_thr, int(k0 + 1u));
                            float w_scale = proj_weight * mix_f(t0, t1, u_k - float(k0));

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
                                            wl_minus = (lm.wavelength + lm.wavelength * eps_z / fmax_f(1e-6f, 1.0f - eps_z)) * dopp_factor;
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

            float t_next = t_cur + fmax_f(u_exit, 1e-6f);
            int3 nb = nbrs_2d[cur_tri];
            int next_tri = (exit_edge == 0) ? nb.x : ((exit_edge == 1) ? nb.y : nb.z);

            if (next_tri >= 0) {
                float t_probe = fmin_f(t_end, t_next + 1e-5f);
                float3 pp = ps + t_probe * pd;
                float pr = sqrtf(pp.x * pp.x + pp.y * pp.y);
                int3 nti = tris_2d[next_tri];
                float ba, bb, bg;
                barycentric_2d(verts_2d[nti.x], verts_2d[nti.y], verts_2d[nti.z], pr, pp.z, ba, bb, bg);
                if (ba >= -1e-4f && bb >= -1e-4f && bg >= -1e-4f) {
                    t_cur = t_next;
                    cur_tri = next_tri;
                } else {
                    t_cur = t_probe;
                    cur_tri = locate_point_2d_spectral(pr, pp.z, params, verts_2d, tris_2d, grid_offsets, grid_tris);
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
                float sq = sqrtf(fmax_f(0.0f, br * br + ar * q));
                float du = (br >= 0.0f) ? (q / (br + sq)) : ((-br + sq) / ar);
                t_cur += du + 1e-5f;
                jumped_to_aabb = true;
            } else if (r2 > bx1_sq) {
                if (ar <= 1e-12f || br >= 0.0f) break;
                float q = r2 - bx1_sq;
                float disc = br * br - ar * q;
                if (disc <= 0.0f) break;
                t_cur += q / (-br + sqrtf(disc)) + 1e-5f;
                jumped_to_aabb = true;
            }
            if (jumped_to_aabb) {
                if (t_cur >= t_end - 1e-6f) break;
                float3 pj = ps + t_cur * pd;
                cur_tri = locate_point_2d_spectral(sqrtf(pj.x * pj.x + pj.y * pj.y), pj.z, params, verts_2d, tris_2d, grid_offsets, grid_tris);
                continue;
            }

            float r = sqrtf(r2);
            int ix = clamp_i(int((r - bx0) * b_inv_gx), 0, int(BG) - 1);
            int iy = clamp_i(int((p.z - by0) * b_inv_gy), 0, int(BG) - 1);

            float r0 = bx0 + float(ix) * b_cell_dx;
            float r1 = r0 + b_cell_dx;
            float z0 = by0 + float(iy) * b_cell_dy;
            float z1 = z0 + b_cell_dy;

            float u_cell = fmin_f(rem, box_exit_distance(p.x, p.y, p.z, r2, pd.x, pd.y, pd.z, ar, r0, r1, z0, z1));

            uint32_t bcell = uint32_t(iy) * BG + uint32_t(ix);
            uint32_t b_start = bgrid_offsets[bcell];
            uint32_t b_end   = bgrid_offsets[bcell + 1u];

            if (b_start < b_end) {
                float best_u = u_cell + 5e-5f;
                int best_tri = -1;
                for (uint32_t bi = b_start; bi < b_end; ++bi) {
                    int eid = bgrid_edges[bi];
                    float4 p01 = bedge_p01[eid];
                    float4 nc  = bedge_nc[eid];
                    float u_in = intersect_boundary_segment_entry(
                        p.z, r2, br, ar, pd.z,
                        f4_xy(p01), f4_zw(p01), nc.x, nc.y, nc.z, nc.w, best_u
                    );
                    if (u_in < best_u) { best_u = u_in; best_tri = bedge_tri[eid]; }
                }
                if (best_tri >= 0 && best_u <= rem) {
                    t_cur += best_u;
                    cur_tri = best_tri;
                    continue;
                }
            }
            t_cur += fmax_f(u_cell + 2e-5f, 2e-5f);
            if (t_cur < t_end - 1e-6f) {
                float3 pn = ps + t_cur * pd;
                cur_tri = locate_point_2d_spectral(sqrtf(pn.x * pn.x + pn.y * pn.y), pn.z, params, verts_2d, tris_2d, grid_offsets, grid_tris);
            }
        }
    }
}

// ============================================================================
// 32-lane Warp-Cooperative 3D Neutral Beam / CXRS / BES-MSE Volume Integrator
// ============================================================================
CUDA_D inline float sample_beam_atten_1d(const float *atten, uint32_t n_atten, float w) {
    if (n_atten <= 1u) return atten[0];
    float fz = clamp_f(w * float(n_atten - 1u), 0.0f, float(n_atten - 1u));
    uint32_t z0 = umin_u(uint32_t(fz), n_atten - 2u);
    float tz = fz - float(z0);
    return mix_f(atten[z0], atten[z0 + 1u], tz);
}

CUDA_D inline float4 sample_beam_grid_3d(
    const float4 *grid, uint32_t nx, uint32_t ny, uint32_t nz,
    float u, float v, float w
) {
    float fx = clamp_f(0.5f * (u + 1.0f) * float(nx - 1u), 0.0f, float(nx - 1u));
    float fy = clamp_f(0.5f * (v + 1.0f) * float(ny - 1u), 0.0f, float(ny - 1u));
    float fz = clamp_f(w * float(nz - 1u), 0.0f, float(nz - 1u));

    uint32_t x0 = umin_u(uint32_t(fx), nx - 2u);
    uint32_t y0 = umin_u(uint32_t(fy), ny - 2u);
    uint32_t z0 = umin_u(uint32_t(fz), nz - 2u);
    float tx = fx - float(x0);
    float ty = fy - float(y0);
    float tz = fz - float(z0);

    uint32_t stride_y = nx;
    uint32_t stride_z = nx * ny;
    uint32_t base0 = z0 * stride_z + y0 * stride_y + x0;
    uint32_t base1 = base0 + stride_z;

    float4 c00 = mix_f4(grid[base0],                grid[base0 + 1u],            tx);
    float4 c10 = mix_f4(grid[base0 + stride_y],     grid[base0 + stride_y + 1u], tx);
    float4 c01 = mix_f4(grid[base1],                grid[base1 + 1u],            tx);
    float4 c11 = mix_f4(grid[base1 + stride_y],     grid[base1 + stride_y + 1u], tx);

    return mix_f4(mix_f4(c00, c10, ty), mix_f4(c01, c11, ty), tz);
}

CUDA_D inline void integrate_beams_spectral_coop(
    float3 w_origin, float3 w_dir, float t_hit,
    float proj_weight,
    float my_thr,
    const SpectralParams &params,
    const float4         *beam_blob,
    float                *tg_spec,
    float                *spec_row,
    bool                  use_shared,
    uint32_t              lane
) {
    const BeamMeta *beams = reinterpret_cast<const BeamMeta *>(beam_blob);
    float inv_span = float(CONT_KNOTS - 1u) / fmax_f(1e-9f, params.max_wavelength - params.min_wavelength);

    for (uint32_t b_idx = 0u; b_idx < params.n_beams; ++b_idx) {
        BeamMeta bm = beams[b_idx];
        uint32_t n_lines = bm.offsets_a.w;
        if (n_lines == 0u) continue;

        float3 bs = make_f3(
            dot3(f4_xyz(bm.w2b_row0), w_origin) + bm.w2b_row0.w,
            dot3(f4_xyz(bm.w2b_row1), w_origin) + bm.w2b_row1.w,
            dot3(f4_xyz(bm.w2b_row2), w_origin) + bm.w2b_row2.w
        );
        float3 bd = make_f3(
            dot3(f4_xyz(bm.w2b_row0), w_dir),
            dot3(f4_xyz(bm.w2b_row1), w_dir),
            dot3(f4_xyz(bm.w2b_row2), w_dir)
        );

        float sigma0      = bm.b2p_rot0.w;
        float tanx        = bm.b2p_rot1.w;
        float tany        = bm.b2p_rot2.w;
        float beam_len    = bm.geom_params.x;
        float clamp_sigma = bm.geom_params.y;
        float step_size   = bm.geom_params.z;
        float speed_ms    = bm.geom_params.w;

        float max_tan = fmax_f(tanx, tany);
        float r_max   = clamp_sigma * sqrtf(sigma0 * sigma0 + (beam_len * max_tan) * (beam_len * max_tan));

        float t_enter, t_exit;
        if (!intersect_cylinder(bs, bd, r_max, 0.0f, beam_len, t_hit, t_enter, t_exit)) {
            continue;
        }
        float seg_len = t_exit - t_enter;
        if (seg_len <= 1e-7f) continue;

        uint32_t nx    = bm.dims.x;
        uint32_t ny    = bm.dims.y;
        uint32_t nz    = bm.dims.z;
        uint32_t flags = bm.dims.w;
        bool analytic_gauss = ((flags & BEAM_FLAG_ANALYTIC_GAUSS) != 0u);
        bool has_bfield     = ((flags & BEAM_FLAG_HAS_BFIELD) != 0u);

        uint32_t lm_off_f4   = bm.offsets_a.x;
        uint32_t att_off_f4  = bm.offsets_a.y;
        uint32_t bf_off_f4   = bm.offsets_a.z;
        uint32_t n_atten     = bm.offsets_b.x;
        uint32_t min_samples = bm.offsets_b.y;
        uint32_t w2p_off_f4  = bm.offsets_b.z;

        const BeamLineMeta *blines = reinterpret_cast<const BeamLineMeta *>(beam_blob + lm_off_f4);
        const float *atten_ptr     = reinterpret_cast<const float *>(beam_blob + att_off_f4);
        const float4 *bf_grid      = beam_blob + bf_off_f4;

        float3 w2p_r0 = f4_xyz(beam_blob[w2p_off_f4 + 0u]);
        float3 w2p_r1 = f4_xyz(beam_blob[w2p_off_f4 + 1u]);
        float3 w2p_r2 = f4_xyz(beam_blob[w2p_off_f4 + 2u]);
        float3 obs_dir_p = normalize3(make_f3(dot3(w2p_r0, w_dir), dot3(w2p_r1, w_dir), dot3(w2p_r2, w_dir)));

        float min_step    = fmax_f(1e-4f, 0.2f * sigma0);
        float target_step = fmin_f(fmax_f(step_size, min_step), fmax_f(0.35f * sigma0, 0.005f));
        uint32_t n_steps  = clamp_u(uint32_t(ceilf(seg_len / target_step)), umax_u(min_samples, 16u), 512u);
        float dt          = seg_len / float(n_steps);
        float ds_world    = dt * length3(bd);
        float clamp_sig2  = clamp_sigma * clamp_sigma;
        float inv_clamp   = 1.0f / fmax_f(1e-6f, clamp_sigma);
        float inv_len     = 1.0f / fmax_f(1e-6f, beam_len);
        float s02         = sigma0 * sigma0;

        for (uint32_t s = 0u; s < n_steps; ++s) {
            float t_mid = t_enter + (float(s) + 0.5f) * dt;
            float3 p    = bs + t_mid * bd;
            if (p.z < 0.0f || p.z > beam_len) continue;

            float ztx = p.z * tanx;
            float zty = p.z * tany;
            float sx  = sqrtf(s02 + ztx * ztx);
            float sy  = sqrtf(s02 + zty * zty);
            float nx_r = p.x / sx;
            float ny_r = p.y / sy;
            float norm_r2 = nx_r * nx_r + ny_r * ny_r;
            if (norm_r2 > clamp_sig2) continue;

            float w_coord = clamp_f(p.z * inv_len, 0.0f, 1.0f);
            float n_beam = 1.0f;
            if (analytic_gauss) {
                float n_lin = sample_beam_atten_1d(atten_ptr, n_atten, w_coord);
                if (n_lin <= 0.0f) continue;
                n_beam = n_lin * expf(-0.5f * norm_r2) / (2.0f * PI_F * sx * sy);
                if (n_beam <= 0.0f) continue;
            }

            float u_coord = clamp_f(nx_r * inv_clamp, -1.0f, 1.0f);
            float v_coord = clamp_f(ny_r * inv_clamp, -1.0f, 1.0f);

            float3 b_vec = make_f3(0.0f);
            float b_magn = 0.0f;
            float cos_sqr = 0.0f, sin_sqr = 1.0f;
            if (has_bfield) {
                b_vec = f4_xyz(sample_beam_grid_3d(bf_grid, nx, ny, nz, u_coord, v_coord, w_coord));
                b_magn = length3(b_vec);
                if (b_magn > 1e-12f) {
                    float cdot = dot3(b_vec, obs_dir_p) / b_magn;
                    cos_sqr = cdot * cdot;
                    sin_sqr = fmax_f(0.0f, 1.0f - cos_sqr);
                }
            }

            for (uint32_t l = 0u; l < n_lines; ++l) {
                BeamLineMeta blm = blines[l];
                float4 s0 = sample_beam_grid_3d(beam_blob + blm.slot0_off_f4, nx, ny, nz, u_coord, v_coord, w_coord);
                float rad = s0.x * n_beam * ds_world;
                if (rad <= 0.0f || (s0.y <= 0.0f && s0.z <= 0.0f)) continue;

                float4 s1 = ((blm.flags & 1u) != 0u)
                    ? beam_blob[blm.slot1_off_f4]
                    : sample_beam_grid_3d(beam_blob + blm.slot1_off_f4, nx, ny, nz, u_coord, v_coord, w_coord);

                if (blm.lineshape_type == LINESHAPE_BES_MSE) {
                    float3 bdir_loc;
                    if (p.z <= 0.0f) {
                        bdir_loc = make_f3(0.0f, 0.0f, 1.0f);
                    } else {
                        float ztx2 = ztx * ztx;
                        float zty2 = zty * zty;
                        bdir_loc = normalize3(make_f3(
                            p.x * ztx2 / (s02 + ztx2),
                            p.y * zty2 / (s02 + zty2),
                            p.z
                        ));
                    }
                    float3 bdir_p = normalize3(make_f3(
                        dot3(f4_xyz(bm.b2p_rot0), bdir_loc),
                        dot3(f4_xyz(bm.b2p_rot1), bdir_loc),
                        dot3(f4_xyz(bm.b2p_rot2), bdir_loc)
                    ));
                    float3 v_beam_p = bdir_p * speed_ms;
                    float wl_center = blm.wavelength * (1.0f + dot3(v_beam_p, obs_dir_p) * INV_SPEED_LIGHT);

                    float u_k = clamp_f((wl_center - params.min_wavelength) * inv_span, 0.0f, float(CONT_KNOTS - 1u));
                    uint32_t k0 = umin_u(uint32_t(floorf(u_k)), CONT_KNOTS - 2u);
                    float t0 = warp_shfl(my_thr, int(k0));
                    float t1 = warp_shfl(my_thr, int(k0 + 1u));
                    float w_scale = proj_weight * mix_f(t0, t1, u_k - float(k0));

                    float sigma = s0.y;
                    float stark_split = has_bfield ? (BES_STARK_FACTOR * length3(cross3(v_beam_p, b_vec))) : 0.0f;

                    if (stark_split <= 1e-12f) {
                        splat_gaussian_line_coop(rad, wl_center, sigma, w_scale, params, tg_spec, spec_row, use_shared, lane);
                    } else {
                        float w_s1  = s1.x;
                        float w_pi2 = s1.y;
                        float w_pi3 = s1.z;
                        float w_pi4 = s1.w;
                        float w_s0  = fmax_f(0.0f, 1.0f - 2.0f * (w_s1 + w_pi2 + w_pi3 + w_pi4));

                        splat_gaussian_line_coop(rad * w_s0,  wl_center,                      sigma, w_scale, params, tg_spec, spec_row, use_shared, lane);
                        splat_gaussian_line_coop(rad * w_s1,  wl_center + stark_split,        sigma, w_scale, params, tg_spec, spec_row, use_shared, lane);
                        splat_gaussian_line_coop(rad * w_s1,  wl_center - stark_split,        sigma, w_scale, params, tg_spec, spec_row, use_shared, lane);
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

                    float dopp_factor = 1.0f + dot3(f4_xyz(s1), obs_dir_p) * INV_SPEED_LIGHT;
                    float wl_center   = blm.wavelength * dopp_factor;

                    float u_k = clamp_f((wl_center - params.min_wavelength) * inv_span, 0.0f, float(CONT_KNOTS - 1u));
                    uint32_t k0 = umin_u(uint32_t(floorf(u_k)), CONT_KNOTS - 2u);
                    float t0 = warp_shfl(my_thr, int(k0));
                    float t1 = warp_shfl(my_thr, int(k0 + 1u));
                    float w_scale = proj_weight * mix_f(t0, t1, u_k - float(k0));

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
                                    wl_minus = (blm.wavelength + blm.wavelength * eps_z / fmax_f(1e-6f, 1.0f - eps_z)) * dopp_factor;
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
// Shared 32-lane warp-cooperative spectral path tracer
// ============================================================================
CUDA_D inline void trace_spectral_ray_coop(
    float3 ray_origin, float3 ray_dir, float proj_weight,
    uint32_t rng, size_t row_idx,
    const BVHAccelView    &accel,
    const SpectralParams  &params,
    const InstanceInfo    *instances,
    const MeshInfo        *meshes,
    const float3          *verts_3d,
    const uint3           *tris_3d,
    const float3          *vnorms_3d,
    const uint3           *vnorm_tris,
    const MaterialInfo    *materials,
    const float2          *nk_table,
    const float2          *verts_2d,
    const int3            *tris_2d,
    const int3            *nbrs_2d,
    const uint32_t        *grid_off,
    const int32_t         *grid_tris,
    const float4          *bedge_p01,
    const float4          *bedge_nc,
    const int32_t         *bedge_tri,
    const uint32_t        *bgrid_off,
    const int32_t         *bgrid_edges,
    const LineMeta        *line_meta,
    const float4          *line_rad_sig,
    const float4          *line_vel,
    const float4          *tri_bfield,
    const float           *tri_cont,
    const uint8_t         *tri_flags,
    const float4          *beam_blob,
    float                 *spec_row,
    uint32_t              *out_rays,
    float                 *tg_spec,
    bool                   use_shared,
    uint32_t               lane
) {
    float my_thr  = 1.0f;
    float my_cont = 0.0f;
    bool any_cont = false;
    uint32_t ray_counter = 0u;

    for (uint32_t depth = 0u; depth <= params.max_depth; ++depth) {
        ray_counter += 1u;

        if (depth >= params.extinction_min_depth) {
            if (depth >= params.max_depth || rand_uniform(rng) < params.extinction_prob) {
                break;
            }
            my_thr *= 1.0f / (1.0f - params.extinction_prob);
        }

        // Only lane 0 queries the 2-level BVH, then broadcasts to all 32 warp lanes!
        uint32_t hit_wall_u = 0u;
        float t_hit = 1e6f;
        uint32_t hit_inst = 0u, hit_prim = 0u;
        float2 hit_bc = make_f2(0.0f);
        if (lane == 0u) {
            RayHit hit = intersect_tlas(accel, ray_origin, ray_dir, 1e-5f, 1e6f);
            if (hit.hit) {
                hit_wall_u = 1u;
                t_hit      = hit.distance;
                hit_inst   = hit.instance_id;
                hit_prim   = hit.primitive_id;
                hit_bc     = hit.bc;
            }
        }
        bool hit_wall = (warp_broadcast0_u(hit_wall_u) != 0u);
        t_hit         = warp_broadcast0_f(t_hit);
        hit_inst      = warp_broadcast0_u(hit_inst);
        hit_prim      = warp_broadcast0_u(hit_prim);
        hit_bc        = make_f2(warp_broadcast0_f(hit_bc.x), warp_broadcast0_f(hit_bc.y));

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
        ray_origin = hit_pt + fmax_f(1e-4f, 1e-5f * t_hit) * g_world;

        if (mat.type == MAT_ROUGH_CONDUCTOR) {
            float3 T, B;
            build_orthonormal_basis(n_world, T, B);
            float3 i_loc = make_f3(dot3(wo, T), dot3(wo, B), dot3(wo, n_world));
            if (i_loc.z <= 1e-6f) break;

            float e1 = rand_uniform(rng), e2 = rand_uniform(rng);
            float rough = mat.roughness;
            float r2 = rough * rough;
            float theta = atanf(rough * sqrtf(e1 / fmax_f(1e-7f, 1.0f - e1)));
            float phi = 2.0f * PI_F * e2;
            float sin_t = sinf(theta);
            float3 h_loc = make_f3(cosf(phi) * sin_t, sinf(phi) * sin_t, cosf(theta));

            float idoth = dot3(i_loc, h_loc);
            float3 o_loc = 2.0f * idoth * h_loc - i_loc;
            if (o_loc.z <= 1e-6f) break;

            float G = smith_g1_ggx(i_loc.z, r2) * smith_g1_ggx(o_loc.z, r2);
            float ci = fabsf(dot3(o_loc, h_loc));
            float geom_w = (G * ci) / fmax_f(1e-7f, i_loc.z * h_loc.z);

            float2 nk = nk_table[mat.nk_offset + lane];
            my_thr *= geom_w * fresnel_conductor(ci, nk.x, nk.y);
            ray_dir = normalize3(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);

        } else if (mat.type == MAT_CONDUCTOR) {
            float ci = dot3(wo, n_world);
            if (ci <= 1e-6f) break;
            float2 nk = nk_table[mat.nk_offset + lane];
            my_thr *= fresnel_conductor(ci, nk.x, nk.y);
            ray_dir = normalize3(2.0f * ci * n_world - wo);

        } else if (mat.type == MAT_LAMBERT) {
            float3 T, B;
            build_orthonormal_basis(n_world, T, B);
            float e1 = rand_uniform(rng), e2 = rand_uniform(rng);
            float r_disk = sqrtf(e1), phi = 2.0f * PI_F * e2;
            float3 o_loc = make_f3(r_disk * cosf(phi), r_disk * sinf(phi), sqrtf(fmax_f(0.0f, 1.0f - e1)));
            float2 nk = nk_table[mat.nk_offset + lane];
            my_thr *= nk.x;
            ray_dir = normalize3(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);
        }
    }

    float inv_span = float(CONT_KNOTS - 1u) / fmax_f(1e-9f, params.max_wavelength - params.min_wavelength);
    uint32_t n_chunks = (params.bins + 31u) >> 5u;
    bool add_cont = (params.has_continuum != 0u) && any_cont;
    for (uint32_t chunk = 0u; chunk < n_chunks; ++chunk) {
        uint32_t b = (chunk << 5u) + lane;
        uint32_t bc = umin_u(b, params.bins - 1u);
        float c_interp = 0.0f;
        if (add_cont) {
            float wl = params.min_wavelength + (float(bc) + 0.5f) * params.delta_wavelength;
            float u = clamp_f((wl - params.min_wavelength) * inv_span, 0.0f, float(CONT_KNOTS - 1u));
            uint32_t k0 = umin_u(uint32_t(floorf(u)), CONT_KNOTS - 2u);
            float c0 = warp_shfl(my_cont, int(k0));
            float c1 = warp_shfl(my_cont, int(k0 + 1u));
            c_interp = mix_f(c0, c1, u - float(k0));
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
// KERNEL: 32-Thread Warp-Cooperative Spectral Observer0D / Multi-Chord Fan
//   blockDim = (32, warps_per_block, 1)
//   gridDim  = (ceil(cur_samples / warps_per_block), n_chords, 1)
// ============================================================================
__global__ void render_observer0d_spectral(
    BVHAccelView         accel,
    SpectralParams       params,
    const InstanceInfo  *instances,
    const MeshInfo      *meshes,
    const float3        *verts_3d,
    const uint3         *tris_3d,
    const float3        *vnorms_3d,
    const uint3         *vnorm_tris,
    const MaterialInfo  *materials,
    const float2        *nk_table,
    const float2        *verts_2d,
    const int3          *tris_2d,
    const int3          *nbrs_2d,
    const uint32_t      *grid_off,
    const int32_t       *grid_tris,
    const float4        *bedge_p01,
    const float4        *bedge_nc,
    const int32_t       *bedge_tri,
    const uint32_t      *bgrid_off,
    const int32_t       *bgrid_edges,
    const LineMeta      *line_meta,
    const float4        *line_rad_sig,
    const float4        *line_vel,
    const float4        *tri_bfield,
    const float         *tri_cont,
    float               *out_spectra,
    uint32_t            *out_rays,
    const uint8_t       *tri_flags,
    const ChordGeom     *chords,
    const float4        *beam_blob,
    uint32_t             shared_stride_floats
) {
    extern __shared__ float smem_spec[];

    uint32_t lane         = threadIdx.x;
    uint32_t warp_id      = threadIdx.y;
    uint32_t sample_local = blockIdx.x * blockDim.y + warp_id;
    uint32_t chord_id     = blockIdx.y;
    if (sample_local >= params.cur_samples || chord_id >= params.n_chords) return;

    size_t row_idx = size_t(chord_id) * size_t(params.cur_samples) + size_t(sample_local);
    bool use_shared = (params.bins <= SHARED_SPEC_MAX_BINS);
    float *tg_spec  = smem_spec + size_t(warp_id) * size_t(shared_stride_floats);
    float *spec_row = out_spectra + row_idx * size_t(params.bins);

    if (use_shared) {
        for (uint32_t b = lane; b < params.bins; b += 32u) tg_spec[b] = 0.0f;
    } else {
        for (uint32_t b = lane; b < params.bins; b += 32u) spec_row[b] = 0.0f;
    }

    uint32_t sample_id  = params.sample_offset + sample_local;
    uint32_t chord_seed = (params.seed ^ (chord_id * 2654435761u)) | 1u;
    uint32_t rng = (sample_id + 1u) * 1664525u ^ (chord_seed * 1013904223u) ^ 0x9e3779b9u;
    pcg_next(rng);

    ChordGeom cg = chords[chord_id];
    float3 obs_origin  = f4_xyz(cg.origin_rad);
    float3 obs_right   = f4_xyz(cg.right_cos);
    float3 obs_up      = f4_xyz(cg.up_type);
    float3 obs_forward = f4_xyz(cg.fwd_sens);

    float3 ray_origin, ray_dir;
    float proj_weight;
    if (cg.up_type.w >= 0.5f) {
        float radius  = cg.origin_rad.w;
        float cos_max = cg.right_cos.w;
        float4 q4 = sobol4_owen(sample_id, chord_seed);
        float r_disk = radius * sqrtf(q4.x), phi_p = 2.0f * PI_F * q4.y;
        float cos_t = 1.0f - q4.z * (1.0f - cos_max);
        float sin_t = sqrtf(fmax_f(0.0f, 1.0f - cos_t * cos_t));
        float phi_d = 2.0f * PI_F * q4.w;
        float3 ldir = make_f3(sin_t * cosf(phi_d), sin_t * sinf(phi_d), cos_t);
        ray_origin  = obs_origin + (r_disk * cosf(phi_p)) * obs_right + (r_disk * sinf(phi_p)) * obs_up;
        ray_dir     = normalize3(ldir.x * obs_right + ldir.y * obs_up + ldir.z * obs_forward);
        proj_weight = cos_t;
    } else {
        ray_origin  = obs_origin;
        ray_dir     = normalize3(obs_forward);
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
// KERNEL: 2D Imaging Spectroscopy PinholeCamera
// ============================================================================
__global__ void render_pinhole_spectral(
    BVHAccelView         accel,
    SpectralParams       params,
    const InstanceInfo  *instances,
    const MeshInfo      *meshes,
    const float3        *verts_3d,
    const uint3         *tris_3d,
    const float3        *vnorms_3d,
    const uint3         *vnorm_tris,
    const MaterialInfo  *materials,
    const float2        *nk_table,
    const float2        *verts_2d,
    const int3          *tris_2d,
    const int3          *nbrs_2d,
    const uint32_t      *grid_off,
    const int32_t       *grid_tris,
    const float4        *bedge_p01,
    const float4        *bedge_nc,
    const int32_t       *bedge_tri,
    const uint32_t      *bgrid_off,
    const int32_t       *bgrid_edges,
    const LineMeta      *line_meta,
    const float4        *line_rad_sig,
    const float4        *line_vel,
    const float4        *tri_bfield,
    const float         *tri_cont,
    float               *out_spectra,
    uint32_t            *out_rays,
    const uint8_t       *tri_flags,
    const uint2         *pixel_coords,
    const float4        *beam_blob,
    uint32_t             shared_stride_floats
) {
    extern __shared__ float smem_spec[];

    uint32_t lane         = threadIdx.x;
    uint32_t warp_id      = threadIdx.y;
    uint32_t sample_local = blockIdx.x * blockDim.y + warp_id;
    uint32_t px_local     = blockIdx.y;
    if (sample_local >= params.cur_samples || px_local >= params.n_chords) return;

    size_t row_idx = size_t(px_local) * size_t(params.cur_samples) + size_t(sample_local);
    bool use_shared = (params.bins <= SHARED_SPEC_MAX_BINS);
    float *tg_spec  = smem_spec + size_t(warp_id) * size_t(shared_stride_floats);
    float *spec_row = out_spectra + row_idx * size_t(params.bins);

    if (use_shared) {
        for (uint32_t b = lane; b < params.bins; b += 32u) tg_spec[b] = 0.0f;
    } else {
        for (uint32_t b = lane; b < params.bins; b += 32u) spec_row[b] = 0.0f;
    }

    uint2 px = pixel_coords[px_local];
    uint32_t sample_id = params.sample_offset + sample_local;
    uint32_t px_seed = (px.x * 1973u + px.y * 9277u + params.seed * 26699u + 7919u) | 1u;
    uint32_t rng = (sample_id + 1u) * 1664525u ^ (px_seed * 1013904223u) ^ 0x9e3779b9u;
    pcg_next(rng);

    float3 cam_origin  = f4_xyz(params.cam_origin_sx);
    float  start_x     = params.cam_origin_sx.w;
    float3 cam_right   = f4_xyz(params.cam_right_sy);
    float  start_y     = params.cam_right_sy.w;
    float3 cam_up      = f4_xyz(params.cam_up_delta);
    float  delta       = params.cam_up_delta.w;
    float3 cam_forward = f4_xyz(params.cam_fwd_sens);

    float2 q2 = sobol2_owen(sample_id, px_seed);
    float pixel_x = start_x - delta * (float(px.x) + 0.5f);
    float pixel_y = start_y - delta * (float(px.y) + 0.5f);
    float dx = (q2.x - 0.5f) * delta + pixel_x;
    float dy = (q2.y - 0.5f) * delta + pixel_y;
    float inv_len = rsqrt_f(dx * dx + dy * dy + 1.0f);
    float dz = inv_len;
    float3 local_dir = make_f3(dx * inv_len, dy * inv_len, dz);
    float3 ray_dir = normalize3(local_dir.x * cam_right + local_dir.y * cam_up + local_dir.z * cam_forward);

    trace_spectral_ray_coop(
        cam_origin, ray_dir, dz, rng, row_idx,
        accel, params, instances, meshes, verts_3d, tris_3d, vnorms_3d, vnorm_tris, materials, nk_table,
        verts_2d, tris_2d, nbrs_2d, grid_off, grid_tris, bedge_p01, bedge_nc, bedge_tri, bgrid_off, bgrid_edges,
        line_meta, line_rad_sig, line_vel, tri_bfield, tri_cont, tri_flags, beam_blob,
        spec_row, out_rays, tg_spec, use_shared, lane
    );
}

// ============================================================================
// GPU-Side Overflow-Free Parallel Welford + Chan Spectral Reduction Kernels
//   blockDim = (32, 8, 1)
// ============================================================================
__global__ void reduce_spectra_stats(
    ReduceSpectraParams params,
    const float        *spectra,      // [n_chords, cur_samples, bins]
    float              *out_mean,     // [n_chords, bins]
    float              *out_sqrt_m2   // [n_chords, bins] = sqrt(M2)
) {
    uint32_t tx       = threadIdx.x;  // 0..31
    uint32_t ty       = threadIdx.y;  // 0..7
    uint32_t b        = blockIdx.x * 32u + tx;
    uint32_t chord_id = blockIdx.y;
    if (chord_id >= params.n_chords) return;

    uint32_t cur  = params.cur_samples;
    uint32_t bins = params.bins;
    size_t chord_spec_off = size_t(chord_id) * size_t(cur) * size_t(bins);

    float m  = 0.0f;
    float m2 = 0.0f;
    float sc = 0.0f;
    float inv_sc = 0.0f;
    uint32_t n = 0u;

    if (b < bins) {
        size_t stride_s = size_t(8u) * size_t(bins);
        size_t idx = chord_spec_off + size_t(ty) * size_t(bins) + size_t(b);
        for (uint32_t s = ty; s < cur; s += 8u) {
            float x = spectra[idx];
            idx += stride_s;
            float ax = fabsf(x);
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

    __shared__ float tg_m[8][32];
    __shared__ float tg_m2[8][32];
    __shared__ float tg_s[8][32];
    __shared__ uint32_t tg_n[8][32];

    tg_m[ty][tx]  = m;
    tg_m2[ty][tx] = m2;
    tg_s[ty][tx]  = sc;
    tg_n[ty][tx]  = n;
    __syncthreads();

    for (uint32_t stride = 4u; stride > 0u; stride >>= 1u) {
        if (ty < stride && b < bins) {
            uint32_t na = tg_n[ty][tx];
            uint32_t nb = tg_n[ty + stride][tx];
            if (nb > 0u) {
                if (na == 0u) {
                    tg_m[ty][tx]  = tg_m[ty + stride][tx];
                    tg_m2[ty][tx] = tg_m2[ty + stride][tx];
                    tg_s[ty][tx]  = tg_s[ty + stride][tx];
                    tg_n[ty][tx]  = nb;
                } else {
                    float sa = tg_s[ty][tx];
                    float sb = tg_s[ty + stride][tx];
                    float smax = fmax_f(sa, sb);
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
        __syncthreads();
    }

    if (ty == 0u && b < bins) {
        size_t out_idx = size_t(chord_id) * size_t(bins) + size_t(b);
        float s0 = tg_s[0][tx];
        out_mean[out_idx]    = tg_m[0][tx] * s0;
        out_sqrt_m2[out_idx] = sqrtf(fmax_f(0.0f, tg_m2[0][tx])) * s0;
    }
}

__global__ void reduce_spectra_filtered(
    ReduceSpectraParams params,
    const float        *spectra,      // [n_chords, cur_samples, bins]
    const float        *filter_mat,   // [n_filters, bins]
    const uint2        *filter_spans, // [n_filters] = (j0, j1)
    float              *out_mean,     // [n_chords, n_filters]
    float              *out_sqrt_m2   // [n_chords, n_filters] = sqrt(M2)
) {
    uint32_t c        = blockIdx.x;
    uint32_t chord_id = blockIdx.y;
    if (c >= params.n_filters || chord_id >= params.n_chords) return;

    uint32_t tx   = threadIdx.x; // 0..31 (contiguous warp)
    uint32_t ty   = threadIdx.y; // 0..7
    uint32_t cur  = params.cur_samples;
    uint32_t bins = params.bins;
    size_t chord_spec_off = size_t(chord_id) * size_t(cur) * size_t(bins);

    uint2 span = filter_spans[c];
    uint32_t j0 = span.x;
    uint32_t j1 = span.y;
    const float *frow = filter_mat + size_t(c) * size_t(bins);

    float m  = 0.0f;
    float m2 = 0.0f;
    float sc = 0.0f;
    float inv_sc = 0.0f;
    uint32_t n = 0u;

    for (uint32_t s = ty; s < cur; s += 8u) {
        const float *row = spectra + chord_spec_off + size_t(s) * size_t(bins);
        float partial = 0.0f;
        for (uint32_t j = j0 + tx; j < j1; j += 32u) {
            partial += row[j] * frow[j];
        }
        float acc = warp_sum(partial);
        if (tx == 0u) {
            float ax = fabsf(acc);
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

    __shared__ float tg_m[8];
    __shared__ float tg_m2[8];
    __shared__ float tg_s[8];
    __shared__ uint32_t tg_n[8];

    if (tx == 0u) {
        tg_m[ty]  = m;
        tg_m2[ty] = m2;
        tg_s[ty]  = sc;
        tg_n[ty]  = n;
    }
    __syncthreads();

    for (uint32_t stride = 4u; stride > 0u; stride >>= 1u) {
        if (tx == 0u && ty < stride) {
            uint32_t na = tg_n[ty];
            uint32_t nb = tg_n[ty + stride];
            if (nb > 0u) {
                if (na == 0u) {
                    tg_m[ty]  = tg_m[ty + stride];
                    tg_m2[ty] = tg_m2[ty + stride];
                    tg_s[ty]  = tg_s[ty + stride];
                    tg_n[ty]  = nb;
                } else {
                    float sa = tg_s[ty];
                    float sb = tg_s[ty + stride];
                    float smax = fmax_f(sa, sb);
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
        __syncthreads();
    }
    if (tx == 0u && ty == 0u) {
        size_t out_idx = size_t(chord_id) * size_t(params.n_filters) + size_t(c);
        float s0 = tg_s[0];
        out_mean[out_idx]    = tg_m[0] * s0;
        out_sqrt_m2[out_idx] = sqrtf(fmax_f(0.0f, tg_m2[0])) * s0;
    }
}

} // namespace cherab_cuda
