#pragma once

#include "cuda_bvh.cuh"
#include "cuda_math.cuh"

namespace cherab_cuda {

CUDA_D inline int locate_point_2d_plasma(
    float r, float z,
    const GPUParams  &params,
    const float2     *verts_2d,
    const int3       *tris_2d,
    const uint32_t   *grid_offsets,
    const int32_t    *grid_tris
) {
    if (r < params.mesh_r_min || r > params.mesh_r_max ||
        z < params.mesh_z_min || z > params.mesh_z_max) {
        return -1;
    }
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
        if (a >= -1e-5f && b >= -1e-5f && g >= -1e-5f) {
            return cand;
        }
    }
    return -1;
}

CUDA_D inline float integrate_axisymmetric_plasma_mono(
    float3 w_origin, float3 w_dir, float t_hit,
    const GPUParams  &params,
    const float2     *verts_2d,
    const int3       *tris_2d,
    const int3       *nbrs_2d,
    const float      *tri_emissivity,
    const uint32_t   *grid_offsets,
    const int32_t    *grid_tris,
    const float4     *bedge_p01,
    const float4     *bedge_nc,
    const int32_t    *bedge_tri,
    const uint32_t   *bgrid_offsets,
    const int32_t    *bgrid_edges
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
        return 0.0f;
    }
    if (t_end <= t_enter) return 0.0f;

    float bx0 = params.mesh_r_min;
    float bx1 = params.mesh_r_max;
    float by0 = params.mesh_z_min;
    float by1 = params.mesh_z_max;
    float bx0_sq = bx0 * bx0;
    float bx1_sq = bx1 * bx1;

    uint32_t BG = params.bgrid_dim;
    float b_inv_gx = float(BG) / (bx1 - bx0);
    float b_inv_gy = float(BG) / (by1 - by0);
    float b_cell_dx = (bx1 - bx0) / float(BG);
    float b_cell_dy = (by1 - by0) / float(BG);

    float ar = pd.x * pd.x + pd.y * pd.y;
    float total_rad = 0.0f;
    float t_cur = t_enter;

    float3 p0 = ps + t_cur * pd;
    int cur_tri = locate_point_2d_plasma(sqrtf(p0.x * p0.x + p0.y * p0.y), p0.z, params, verts_2d, tris_2d, grid_offsets, grid_tris);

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

            float nr, nz, c;
            edge_inward_line(v1, v2, v0, nr, nz, c);
            float u0 = intersect_edge_exit(p.z, r2, br, ar, pd.z, nr, nz, c, rem);
            edge_inward_line(v2, v0, v1, nr, nz, c);
            float u1 = intersect_edge_exit(p.z, r2, br, ar, pd.z, nr, nz, c, rem);
            edge_inward_line(v0, v1, v2, nr, nz, c);
            float u2 = intersect_edge_exit(p.z, r2, br, ar, pd.z, nr, nz, c, rem);

            float u_exit = rem;
            int exit_edge = -1;
            if (u0 < u_exit) { u_exit = u0; exit_edge = 0; }
            if (u1 < u_exit) { u_exit = u1; exit_edge = 1; }
            if (u2 < u_exit) { u_exit = u2; exit_edge = 2; }

            if (u_exit > 0.0f) {
                total_rad += u_exit * tri_emissivity[cur_tri];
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
                    cur_tri = locate_point_2d_plasma(pr, pp.z, params, verts_2d, tris_2d, grid_offsets, grid_tris);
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
                float disc = br * br + ar * q;
                float sq = sqrtf(fmax_f(0.0f, disc));
                float du = (br >= 0.0f) ? (q / (br + sq)) : ((-br + sq) / ar);
                t_cur += du + 1e-5f;
                jumped_to_aabb = true;
            } else if (r2 > bx1_sq) {
                if (ar <= 1e-12f || br >= 0.0f) break;
                float q = r2 - bx1_sq;
                float disc = br * br - ar * q;
                if (disc <= 0.0f) break;
                float du = q / (-br + sqrtf(disc));
                t_cur += du + 1e-5f;
                jumped_to_aabb = true;
            }
            if (jumped_to_aabb) {
                if (t_cur >= t_end - 1e-6f) break;
                float3 pj = ps + t_cur * pd;
                cur_tri = locate_point_2d_plasma(sqrtf(pj.x * pj.x + pj.y * pj.y), pj.z, params, verts_2d, tris_2d, grid_offsets, grid_tris);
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
                    if (u_in < best_u) {
                        best_u = u_in;
                        best_tri = bedge_tri[eid];
                    }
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
                cur_tri = locate_point_2d_plasma(sqrtf(pn.x * pn.x + pn.y * pn.y), pn.z, params, verts_2d, tris_2d, grid_offsets, grid_tris);
            }
        }
    }

    return total_rad;
}

CUDA_D inline void integrate_axisymmetric_plasma_multi(
    float3 w_origin, float3 w_dir, float t_hit,
    const GPUParams  &params,
    const float2     *verts_2d,
    const int3       *tris_2d,
    const int3       *nbrs_2d,
    const float      *tri_emissivity,
    const uint32_t   *grid_offsets,
    const int32_t    *grid_tris,
    const float4     *bedge_p01,
    const float4     *bedge_nc,
    const int32_t    *bedge_tri,
    const uint32_t   *bgrid_offsets,
    const int32_t    *bgrid_edges,
    float            *seg_rad,
    uint32_t          n_ch
) {
    for (uint32_t c = 0u; c < n_ch; ++c) seg_rad[c] = 0.0f;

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

    float bx0 = params.mesh_r_min;
    float bx1 = params.mesh_r_max;
    float by0 = params.mesh_z_min;
    float by1 = params.mesh_z_max;
    float bx0_sq = bx0 * bx0;
    float bx1_sq = bx1 * bx1;

    uint32_t BG = params.bgrid_dim;
    float b_inv_gx = float(BG) / (bx1 - bx0);
    float b_inv_gy = float(BG) / (by1 - by0);
    float b_cell_dx = (bx1 - bx0) / float(BG);
    float b_cell_dy = (by1 - by0) / float(BG);

    float ar = pd.x * pd.x + pd.y * pd.y;
    float t_cur = t_enter;

    float3 p0 = ps + t_cur * pd;
    int cur_tri = locate_point_2d_plasma(sqrtf(p0.x * p0.x + p0.y * p0.y), p0.z, params, verts_2d, tris_2d, grid_offsets, grid_tris);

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
                uint32_t base = uint32_t(cur_tri) * n_ch;
                for (uint32_t c = 0u; c < n_ch; ++c) {
                    seg_rad[c] += u_exit * tri_emissivity[base + c];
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
                    cur_tri = locate_point_2d_plasma(pr, pp.z, params, verts_2d, tris_2d, grid_offsets, grid_tris);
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
                float disc = br * br + ar * q;
                float sq = sqrtf(fmax_f(0.0f, disc));
                float du = (br >= 0.0f) ? (q / (br + sq)) : ((-br + sq) / ar);
                t_cur += du + 1e-5f;
                jumped_to_aabb = true;
            } else if (r2 > bx1_sq) {
                if (ar <= 1e-12f || br >= 0.0f) break;
                float q = r2 - bx1_sq;
                float disc = br * br - ar * q;
                if (disc <= 0.0f) break;
                float du = q / (-br + sqrtf(disc));
                t_cur += du + 1e-5f;
                jumped_to_aabb = true;
            }
            if (jumped_to_aabb) {
                if (t_cur >= t_end - 1e-6f) break;
                float3 pj = ps + t_cur * pd;
                cur_tri = locate_point_2d_plasma(sqrtf(pj.x * pj.x + pj.y * pj.y), pj.z, params, verts_2d, tris_2d, grid_offsets, grid_tris);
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
                    if (u_in < best_u) {
                        best_u = u_in;
                        best_tri = bedge_tri[eid];
                    }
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
                cur_tri = locate_point_2d_plasma(sqrtf(pn.x * pn.x + pn.y * pn.y), pn.z, params, verts_2d, tris_2d, grid_offsets, grid_tris);
            }
        }
    }
}

CUDA_D inline float trace_path_mono(
    float3 ray_origin, float3 ray_dir,
    const BVHAccelView  &accel,
    const GPUParams     &params,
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
    const float         *tri_emiss,
    const uint32_t      *grid_off,
    const int32_t       *grid_tris,
    const float4        *bedge_p01,
    const float4        *bedge_nc,
    const int32_t       *bedge_tri,
    const uint32_t      *bgrid_off,
    const int32_t       *bgrid_edges,
    uint32_t            &rng,
    uint32_t            &ray_counter
) {
    float throughput = 1.0f;
    float accum = 0.0f;

    for (uint32_t depth = 0u; depth <= params.max_depth; ++depth) {
        ray_counter += 1u;

        if (depth >= params.extinction_min_depth) {
            if (depth >= params.max_depth || rand_uniform(rng) < params.extinction_prob) {
                break;
            }
            throughput /= (1.0f - params.extinction_prob);
        }

        RayHit hit = intersect_tlas(accel, ray_origin, ray_dir, 1e-5f, 1e6f);
        float t_hit = hit.hit ? hit.distance : 1e6f;

        if (params.has_plasma) {
            float p_int = integrate_axisymmetric_plasma_mono(
                ray_origin, ray_dir, t_hit, params,
                verts_2d, tris_2d, nbrs_2d, tri_emiss, grid_off, grid_tris,
                bedge_p01, bedge_nc, bedge_tri, bgrid_off, bgrid_edges
            );
            accum += throughput * p_int;
        }

        if (!hit.hit) break;

        InstanceInfo inst = instances[hit.instance_id];
        MaterialInfo mat  = materials[inst.material_id];
        if (mat.type == MAT_ABSORBING) break;

        float3 wo = -ray_dir;
        float3 g_world, n_world;
        compute_hit_normals(
            inst, meshes[inst.mesh_id], hit.primitive_id, hit.bc,
            verts_3d, tris_3d, vnorms_3d, vnorm_tris, wo, g_world, n_world
        );

        float3 hit_pt = ray_origin + hit.distance * ray_dir;
        ray_origin = hit_pt + fmax_f(1e-4f, 1e-5f * hit.distance) * g_world;

        float2 nk = nk_table[mat.nk_offset];

        if (mat.type == MAT_ROUGH_CONDUCTOR) {
            float3 T, B;
            build_orthonormal_basis(n_world, T, B);
            float3 i_loc = make_f3(dot3(wo, T), dot3(wo, B), dot3(wo, n_world));
            if (i_loc.z <= 1e-6f) break;

            float e1 = rand_uniform(rng);
            float e2 = rand_uniform(rng);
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
            throughput *= ((G * ci) / fmax_f(1e-7f, i_loc.z * h_loc.z)) * fresnel_conductor(ci, nk.x, nk.y);
            ray_dir = normalize3(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);

        } else if (mat.type == MAT_CONDUCTOR) {
            float ci = dot3(wo, n_world);
            if (ci <= 1e-6f) break;
            throughput *= fresnel_conductor(ci, nk.x, nk.y);
            ray_dir = normalize3(2.0f * ci * n_world - wo);

        } else if (mat.type == MAT_LAMBERT) {
            float3 T, B;
            build_orthonormal_basis(n_world, T, B);
            float e1 = rand_uniform(rng);
            float e2 = rand_uniform(rng);
            float r_disk = sqrtf(e1);
            float phi = 2.0f * PI_F * e2;
            float3 o_loc = make_f3(r_disk * cosf(phi), r_disk * sinf(phi), sqrtf(fmax_f(0.0f, 1.0f - e1)));
            throughput *= nk.x;
            ray_dir = normalize3(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);
        }
    }
    return accum;
}

CUDA_D inline void trace_path_multi(
    float3 ray_origin, float3 ray_dir,
    const BVHAccelView  &accel,
    const GPUParams     &params,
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
    const float         *tri_emiss,
    const uint32_t      *grid_off,
    const int32_t       *grid_tris,
    const float4        *bedge_p01,
    const float4        *bedge_nc,
    const int32_t       *bedge_tri,
    const uint32_t      *bgrid_off,
    const int32_t       *bgrid_edges,
    uint32_t            &rng,
    uint32_t            &ray_counter,
    float               *accum,
    uint32_t             n_ch
) {
    float throughput[MAX_CHANNELS];
    float seg_rad[MAX_CHANNELS];
    for (uint32_t c = 0u; c < n_ch; ++c) {
        throughput[c] = 1.0f;
        accum[c] = 0.0f;
    }

    for (uint32_t depth = 0u; depth <= params.max_depth; ++depth) {
        ray_counter += 1u;

        if (depth >= params.extinction_min_depth) {
            if (depth >= params.max_depth || rand_uniform(rng) < params.extinction_prob) {
                break;
            }
            float rr_norm = 1.0f / (1.0f - params.extinction_prob);
            for (uint32_t c = 0u; c < n_ch; ++c) throughput[c] *= rr_norm;
        }

        RayHit hit = intersect_tlas(accel, ray_origin, ray_dir, 1e-5f, 1e6f);
        float t_hit = hit.hit ? hit.distance : 1e6f;

        if (params.has_plasma) {
            integrate_axisymmetric_plasma_multi(
                ray_origin, ray_dir, t_hit, params,
                verts_2d, tris_2d, nbrs_2d, tri_emiss, grid_off, grid_tris,
                bedge_p01, bedge_nc, bedge_tri, bgrid_off, bgrid_edges,
                seg_rad, n_ch
            );
            for (uint32_t c = 0u; c < n_ch; ++c) {
                accum[c] += throughput[c] * seg_rad[c];
            }
        }

        if (!hit.hit) break;

        InstanceInfo inst = instances[hit.instance_id];
        MaterialInfo mat  = materials[inst.material_id];
        if (mat.type == MAT_ABSORBING) break;

        float3 wo = -ray_dir;
        float3 g_world, n_world;
        compute_hit_normals(
            inst, meshes[inst.mesh_id], hit.primitive_id, hit.bc,
            verts_3d, tris_3d, vnorms_3d, vnorm_tris, wo, g_world, n_world
        );

        float3 hit_pt = ray_origin + hit.distance * ray_dir;
        ray_origin = hit_pt + fmax_f(1e-4f, 1e-5f * hit.distance) * g_world;

        if (mat.type == MAT_ROUGH_CONDUCTOR) {
            float3 T, B;
            build_orthonormal_basis(n_world, T, B);
            float3 i_loc = make_f3(dot3(wo, T), dot3(wo, B), dot3(wo, n_world));
            if (i_loc.z <= 1e-6f) break;

            float e1 = rand_uniform(rng);
            float e2 = rand_uniform(rng);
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
            for (uint32_t c = 0u; c < n_ch; ++c) {
                float2 nk = nk_table[mat.nk_offset + c];
                throughput[c] *= geom_w * fresnel_conductor(ci, nk.x, nk.y);
            }
            ray_dir = normalize3(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);

        } else if (mat.type == MAT_CONDUCTOR) {
            float ci = dot3(wo, n_world);
            if (ci <= 1e-6f) break;
            for (uint32_t c = 0u; c < n_ch; ++c) {
                float2 nk = nk_table[mat.nk_offset + c];
                throughput[c] *= fresnel_conductor(ci, nk.x, nk.y);
            }
            ray_dir = normalize3(2.0f * ci * n_world - wo);

        } else if (mat.type == MAT_LAMBERT) {
            float3 T, B;
            build_orthonormal_basis(n_world, T, B);
            float e1 = rand_uniform(rng);
            float e2 = rand_uniform(rng);
            float r_disk = sqrtf(e1);
            float phi = 2.0f * PI_F * e2;
            float3 o_loc = make_f3(r_disk * cosf(phi), r_disk * sinf(phi), sqrtf(fmax_f(0.0f, 1.0f - e1)));
            for (uint32_t c = 0u; c < n_ch; ++c) {
                float2 nk = nk_table[mat.nk_offset + c];
                throughput[c] *= nk.x;
            }
            ray_dir = normalize3(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);
        }
    }
}

CUDA_D inline void sample_observer0d_ray(
    const GPUParams &params,
    uint32_t sample_id,
    float3 &ray_origin,
    float3 &ray_dir,
    float  &proj_weight
) {
    float3 obs_origin  = f4_xyz(params.cam_origin_sx);
    float3 obs_right   = f4_xyz(params.cam_right_sy);
    float3 obs_up      = f4_xyz(params.cam_up_delta);
    float3 obs_forward = f4_xyz(params.cam_fwd_sens);

    if (params.obs_type == OBS_FIBREOPTIC) {
        float radius  = params.cam_origin_sx.w;
        float cos_max = params.cam_right_sy.w;

        float4 q4 = sobol4_owen(sample_id, params.seed);
        float r_disk = radius * sqrtf(q4.x);
        float phi_p  = 2.0f * PI_F * q4.y;
        float lx = r_disk * cosf(phi_p);
        float ly = r_disk * sinf(phi_p);

        float cos_t = 1.0f - q4.z * (1.0f - cos_max);
        float sin_t = sqrtf(fmax_f(0.0f, 1.0f - cos_t * cos_t));
        float phi_d = 2.0f * PI_F * q4.w;
        float3 local_dir = make_f3(sin_t * cosf(phi_d), sin_t * sinf(phi_d), cos_t);

        ray_origin  = obs_origin + lx * obs_right + ly * obs_up;
        ray_dir     = normalize3(local_dir.x * obs_right + local_dir.y * obs_up + local_dir.z * obs_forward);
        proj_weight = cos_t;
    } else {
        ray_origin  = obs_origin;
        ray_dir     = normalize3(obs_forward);
        proj_weight = 1.0f;
    }
}

// ============================================================================
// KERNEL 1: PinholeCamera MONO (n_channels == 1)
// ============================================================================
__global__ void render_pinhole_power_mono(
    BVHAccelView        accel,
    GPUParams           params,
    const InstanceInfo *instances,
    const MeshInfo     *meshes,
    const float3       *verts_3d,
    const uint3        *tris_3d,
    const float3       *vnorms_3d,
    const uint3        *vnorm_tris,
    const MaterialInfo *materials,
    const float2       *nk_table,
    const float        *chan_scale,
    const float2       *verts_2d,
    const int3         *tris_2d,
    const int3         *nbrs_2d,
    const float        *tri_emiss,
    const uint32_t     *grid_off,
    const int32_t      *grid_tris,
    const float4       *bedge_p01,
    const float4       *bedge_nc,
    const int32_t      *bedge_tri,
    const uint32_t     *bgrid_off,
    const int32_t      *bgrid_edges,
    float              *out_sum,
    float              *out_sum2,
    uint32_t           *out_rays
) {
    uint32_t gx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t gy = blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= params.nx || gy >= params.ny) return;

    uint32_t pix_idx = gx * params.ny + gy;
    uint32_t qmc_seed = ((pix_idx + 1u) * 1664525u ^ (params.seed * 1013904223u)) | 1u;
    uint32_t rng = (qmc_seed ^ (params.sample_offset * 374761393u)) | 1u;
    pcg_next(rng);

    float image_delta  = params.cam_up_delta.w;
    float pixel_x      = params.cam_origin_sx.w - image_delta * (float(gx) + 0.5f);
    float pixel_y      = params.cam_right_sy.w  - image_delta * (float(gy) + 0.5f);
    float3 cam_origin  = f4_xyz(params.cam_origin_sx);
    float3 cam_right   = f4_xyz(params.cam_right_sy);
    float3 cam_up      = f4_xyz(params.cam_up_delta);
    float3 cam_forward = f4_xyz(params.cam_fwd_sens);
    float  scale0      = chan_scale[0];

    float mean = 0.0f;
    float m2 = 0.0f;
    uint32_t ray_counter = 0u;

    for (uint32_t s = 0u; s < params.spp; ++s) {
        float2 q2 = sobol2_owen(params.sample_offset + s, qmc_seed);
        float dx = (q2.x - 0.5f) * image_delta + pixel_x;
        float dy = (q2.y - 0.5f) * image_delta + pixel_y;
        float inv_len = rsqrt_f(dx * dx + dy * dy + 1.0f);
        float dz = inv_len;
        float3 local_dir = make_f3(dx * inv_len, dy * inv_len, dz);
        float3 ray_dir = normalize3(local_dir.x * cam_right + local_dir.y * cam_up + local_dir.z * cam_forward);

        float accum = trace_path_mono(
            cam_origin, ray_dir, accel, params,
            instances, meshes, verts_3d, tris_3d, vnorms_3d, vnorm_tris, materials, nk_table,
            verts_2d, tris_2d, nbrs_2d, tri_emiss, grid_off, grid_tris,
            bedge_p01, bedge_nc, bedge_tri, bgrid_off, bgrid_edges,
            rng, ray_counter
        );

        float sample_val = accum * dz * scale0;
        float n_f = float(s + 1u);
        float delta = sample_val - mean;
        mean += delta / n_f;
        m2 += delta * (sample_val - mean);
    }

    out_sum[pix_idx]  = mean;
    out_sum2[pix_idx] = (params.spp > 1u) ? (m2 / float(params.spp - 1u)) : 0.0f;
    out_rays[pix_idx] = ray_counter;
}

// ============================================================================
// KERNEL 2: PinholeCamera MULTI (1 <= n_channels <= 16)
// ============================================================================
__global__ void render_pinhole_power_multi(
    BVHAccelView        accel,
    GPUParams           params,
    const InstanceInfo *instances,
    const MeshInfo     *meshes,
    const float3       *verts_3d,
    const uint3        *tris_3d,
    const float3       *vnorms_3d,
    const uint3        *vnorm_tris,
    const MaterialInfo *materials,
    const float2       *nk_table,
    const float        *chan_scale,
    const float2       *verts_2d,
    const int3         *tris_2d,
    const int3         *nbrs_2d,
    const float        *tri_emiss,
    const uint32_t     *grid_off,
    const int32_t      *grid_tris,
    const float4       *bedge_p01,
    const float4       *bedge_nc,
    const int32_t      *bedge_tri,
    const uint32_t     *bgrid_off,
    const int32_t      *bgrid_edges,
    float              *out_sum,
    float              *out_sum2,
    uint32_t           *out_rays
) {
    uint32_t gx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t gy = blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= params.nx || gy >= params.ny) return;

    uint32_t pix_idx = gx * params.ny + gy;
    uint32_t qmc_seed = ((pix_idx + 1u) * 1664525u ^ (params.seed * 1013904223u)) | 1u;
    uint32_t rng = (qmc_seed ^ (params.sample_offset * 374761393u)) | 1u;
    pcg_next(rng);

    float image_delta  = params.cam_up_delta.w;
    float pixel_x      = params.cam_origin_sx.w - image_delta * (float(gx) + 0.5f);
    float pixel_y      = params.cam_right_sy.w  - image_delta * (float(gy) + 0.5f);
    float3 cam_origin  = f4_xyz(params.cam_origin_sx);
    float3 cam_right   = f4_xyz(params.cam_right_sy);
    float3 cam_up      = f4_xyz(params.cam_up_delta);
    float3 cam_forward = f4_xyz(params.cam_fwd_sens);

    uint32_t n_ch = params.n_channels;
    uint32_t n_out = (params.output_mode == 0u) ? 1u : n_ch;

    float mean[MAX_CHANNELS];
    float m2[MAX_CHANNELS];
    for (uint32_t c = 0u; c < n_out; ++c) {
        mean[c] = 0.0f;
        m2[c] = 0.0f;
    }
    uint32_t ray_counter = 0u;
    float accum[MAX_CHANNELS];

    for (uint32_t s = 0u; s < params.spp; ++s) {
        float2 q2 = sobol2_owen(params.sample_offset + s, qmc_seed);
        float dx = (q2.x - 0.5f) * image_delta + pixel_x;
        float dy = (q2.y - 0.5f) * image_delta + pixel_y;
        float inv_len = rsqrt_f(dx * dx + dy * dy + 1.0f);
        float dz = inv_len;
        float3 local_dir = make_f3(dx * inv_len, dy * inv_len, dz);
        float3 ray_dir = normalize3(local_dir.x * cam_right + local_dir.y * cam_up + local_dir.z * cam_forward);

        trace_path_multi(
            cam_origin, ray_dir, accel, params,
            instances, meshes, verts_3d, tris_3d, vnorms_3d, vnorm_tris, materials, nk_table,
            verts_2d, tris_2d, nbrs_2d, tri_emiss, grid_off, grid_tris,
            bedge_p01, bedge_nc, bedge_tri, bgrid_off, bgrid_edges,
            rng, ray_counter, accum, n_ch
        );

        float n_f = float(s + 1u);
        if (params.output_mode == 0u) {
            float sample_val = 0.0f;
            for (uint32_t c = 0u; c < n_ch; ++c) sample_val += accum[c] * chan_scale[c];
            sample_val *= dz;
            float delta = sample_val - mean[0];
            mean[0] += delta / n_f;
            m2[0] += delta * (sample_val - mean[0]);
        } else {
            for (uint32_t c = 0u; c < n_ch; ++c) {
                float sample_val = accum[c] * dz * chan_scale[c];
                float delta = sample_val - mean[c];
                mean[c] += delta / n_f;
                m2[c] += delta * (sample_val - mean[c]);
            }
        }
    }

    float inv_nm1 = (params.spp > 1u) ? (1.0f / float(params.spp - 1u)) : 0.0f;
    uint32_t out_base = pix_idx * n_out;
    for (uint32_t c = 0u; c < n_out; ++c) {
        out_sum[out_base + c]  = mean[c];
        out_sum2[out_base + c] = m2[c] * inv_nm1;
    }
    out_rays[pix_idx] = ray_counter;
}

// ============================================================================
// KERNEL 3: Observer0D MONO
// ============================================================================
__global__ void render_observer0d_mono(
    BVHAccelView        accel,
    GPUParams           params,
    const InstanceInfo *instances,
    const MeshInfo     *meshes,
    const float3       *verts_3d,
    const uint3        *tris_3d,
    const float3       *vnorms_3d,
    const uint3        *vnorm_tris,
    const MaterialInfo *materials,
    const float2       *nk_table,
    const float        *chan_scale,
    const float2       *verts_2d,
    const int3         *tris_2d,
    const int3         *nbrs_2d,
    const float        *tri_emiss,
    const uint32_t     *grid_off,
    const int32_t      *grid_tris,
    const float4       *bedge_p01,
    const float4       *bedge_nc,
    const int32_t      *bedge_tri,
    const uint32_t     *bgrid_off,
    const int32_t      *bgrid_edges,
    float              *out_samples,
    uint32_t           *out_rays
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= params.nx) return;

    uint32_t sample_id = params.sample_offset + gid;
    uint32_t rng = (sample_id + 1u) * 1664525u ^ (params.seed * 1013904223u) ^ 0x9e3779b9u;
    pcg_next(rng);

    float3 ray_origin, ray_dir;
    float proj_weight;
    sample_observer0d_ray(params, sample_id, ray_origin, ray_dir, proj_weight);

    uint32_t ray_counter = 0u;
    float accum = trace_path_mono(
        ray_origin, ray_dir, accel, params,
        instances, meshes, verts_3d, tris_3d, vnorms_3d, vnorm_tris, materials, nk_table,
        verts_2d, tris_2d, nbrs_2d, tri_emiss, grid_off, grid_tris,
        bedge_p01, bedge_nc, bedge_tri, bgrid_off, bgrid_edges,
        rng, ray_counter
    );

    out_samples[gid] = accum * proj_weight * chan_scale[0];
    out_rays[gid]    = ray_counter;
}

// ============================================================================
// KERNEL 4: Observer0D MULTI
// ============================================================================
__global__ void render_observer0d_multi(
    BVHAccelView        accel,
    GPUParams           params,
    const InstanceInfo *instances,
    const MeshInfo     *meshes,
    const float3       *verts_3d,
    const uint3        *tris_3d,
    const float3       *vnorms_3d,
    const uint3        *vnorm_tris,
    const MaterialInfo *materials,
    const float2       *nk_table,
    const float        *chan_scale,
    const float2       *verts_2d,
    const int3         *tris_2d,
    const int3         *nbrs_2d,
    const float        *tri_emiss,
    const uint32_t     *grid_off,
    const int32_t      *grid_tris,
    const float4       *bedge_p01,
    const float4       *bedge_nc,
    const int32_t      *bedge_tri,
    const uint32_t     *bgrid_off,
    const int32_t      *bgrid_edges,
    float              *out_samples,
    uint32_t           *out_rays
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= params.nx) return;

    uint32_t sample_id = params.sample_offset + gid;
    uint32_t rng = (sample_id + 1u) * 1664525u ^ (params.seed * 1013904223u) ^ 0x9e3779b9u;
    pcg_next(rng);

    float3 ray_origin, ray_dir;
    float proj_weight;
    sample_observer0d_ray(params, sample_id, ray_origin, ray_dir, proj_weight);

    uint32_t n_ch = params.n_channels;
    uint32_t ray_counter = 0u;
    float accum[MAX_CHANNELS];
    trace_path_multi(
        ray_origin, ray_dir, accel, params,
        instances, meshes, verts_3d, tris_3d, vnorms_3d, vnorm_tris, materials, nk_table,
        verts_2d, tris_2d, nbrs_2d, tri_emiss, grid_off, grid_tris,
        bedge_p01, bedge_nc, bedge_tri, bgrid_off, bgrid_edges,
        rng, ray_counter, accum, n_ch
    );

    if (params.output_mode == 0u) {
        float total = 0.0f;
        for (uint32_t c = 0u; c < n_ch; ++c) total += accum[c] * chan_scale[c];
        out_samples[gid] = total * proj_weight;
    } else {
        uint32_t out_base = gid * n_ch;
        for (uint32_t c = 0u; c < n_ch; ++c) {
            out_samples[out_base + c] = accum[c] * proj_weight * chan_scale[c];
        }
    }
    out_rays[gid] = ray_counter;
}

} // namespace cherab_cuda
