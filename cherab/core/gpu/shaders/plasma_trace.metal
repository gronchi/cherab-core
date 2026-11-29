#include <metal_stdlib>
using namespace metal;
using namespace metal::raytracing;

constant float PI_F = 3.14159265358979323846f;

// Material type IDs matching scene_compiler.py
constant uint MAT_ABSORBING       = 0;
constant uint MAT_ROUGH_CONDUCTOR = 1;
constant uint MAT_CONDUCTOR       = 2;
constant uint MAT_LAMBERT         = 3;

// Observer types matching metal_backend.mm
constant uint OBS_PINHOLE    = 0;
constant uint OBS_FIBREOPTIC = 1;
constant uint OBS_SIGHTLINE  = 2;

constant uint MAX_CHANNELS   = 16;

struct GPUParams {
    // Observer transform & geometry — all float4 for 100% exact C++/Metal layout parity
    float4 cam_origin_sx;   // xyz = origin,  w = image_start_x (pinhole) or fibre_radius (fibre)
    float4 cam_right_sy;    // xyz = right,   w = image_start_y (pinhole) or fibre_cos_max (fibre)
    float4 cam_up_delta;    // xyz = up,      w = image_delta
    float4 cam_fwd_sens;    // xyz = forward, w = sensitivity

    uint   nx;              // pinhole nx, or cur_samples for 0D
    uint   ny;              // pinhole ny, or 1 for 0D
    uint   spp;             // pinhole cur_spp, or 1 for 0D
    uint   sample_offset;   // batch offset for RNG

    uint   max_depth;
    uint   extinction_min_depth;
    float  extinction_prob;
    uint   n_channels;      // 1..16

    uint   output_mode;     // 0 = summed across channels (1 output), 1 = per-channel (n_channels outputs)
    uint   obs_type;        // 0 = PinholeCamera, 1 = FibreOptic, 2 = SightLine
    uint   seed;
    uint   pad_a;

    // Plasma volume (axisymmetric 2D mesh inside bounding cylinder)
    uint   has_plasma;
    uint   grid_dim;        // triangle point-location grid dim (e.g. 128)
    float  cyl_r_out;
    float  cyl_r_in;

    float  cyl_z_min;
    float  cyl_z_max;
    uint   bgrid_dim;       // boundary-edge acceleration grid dim (e.g. 64)
    uint   pad0;

    // 2D mesh bounds (r_min, r_max, z_min, z_max)
    float  mesh_r_min;
    float  mesh_r_max;
    float  mesh_z_min;
    float  mesh_z_max;

    // World -> Plasma transform (rows 0, 1, 2)
    float4 w2p_row0;
    float4 w2p_row1;
    float4 w2p_row2;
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

// Fast stateless PCG32 RNG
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

// Barycentric coordinates in 2D triangle (v0, v1, v2)
inline void barycentric_2d(
    float2 v0, float2 v1, float2 v2,
    float px, float py,
    thread float &alpha, thread float &beta, thread float &gamma
) {
    float x1 = v0.x - v2.x;
    float x2 = v2.x - v1.x;
    float x3 = px - v2.x;
    float y1 = v0.y - v2.y;
    float y2 = v1.y - v2.y;
    float y3 = py - v2.y;
    float det = x1 * y2 + y1 * x2;
    if (det == 0.0f) {
        alpha = -1.0f; beta = -1.0f; gamma = -1.0f;
        return;
    }
    float norm = 1.0f / det;
    alpha = norm * (x2 * y3 + y2 * x3);
    beta  = norm * (x1 * y3 - y1 * x3);
    gamma = 1.0f - alpha - beta;
}

// Analytic intersection of 3D ray P(t) = S + t*D with finite Z-aligned cylinder R <= r_out, Z in [z_min, z_max]
inline bool intersect_cylinder(
    float3 s, float3 d, float r_out, float z_min, float z_max,
    float t_max_limit, thread float &t_enter, thread float &t_exit
) {
    float t0 = 0.0f;
    float t1 = t_max_limit;

    if (fabs(d.z) < 1e-12f) {
        if (s.z < z_min || s.z > z_max) return false;
    } else {
        float tz0 = (z_min - s.z) / d.z;
        float tz1 = (z_max - s.z) / d.z;
        if (tz0 > tz1) { float tmp = tz0; tz0 = tz1; tz1 = tmp; }
        t0 = max(t0, tz0);
        t1 = min(t1, tz1);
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
        float tr0 = (-b - sq) * inv2a;
        float tr1 = (-b + sq) * inv2a;
        t0 = max(t0, tr0);
        t1 = min(t1, tr1);
        if (t0 >= t1) return false;
    }

    t_enter = t0;
    t_exit = t1;
    return true;
}

// Analytic exit distance u > 0 of 3D ray P(u) = P0 + u*D from axisymmetric box [r0, r1] x [z0, z1]
inline float box_exit_distance(
    float px, float py, float pz, float r2,
    float dx, float dy, float dz, float ar,
    float r0, float r1, float z0, float z1
) {
    float du_z;
    if (dz > 1e-12f)       du_z = (z1 - pz) / dz;
    else if (dz < -1e-12f) du_z = (z0 - pz) / dz;
    else                   du_z = 1e30f;

    float du_r = 1e30f;
    if (ar > 1e-12f) {
        float br = px * dx + py * dy;
        float q1 = r1 * r1 - r2;
        if (q1 <= 0.0f) {
            du_r = 0.0f;
        } else {
            float disc = br * br + ar * q1;
            float sq = sqrt(max(0.0f, disc));
            du_r = (br >= 0.0f) ? (q1 / (br + sq)) : ((-br + sq) / ar);
        }
        if (r0 > 0.0f && br < 0.0f) {
            float q0 = r2 - r0 * r0;
            if (q0 <= 0.0f) {
                du_r = 0.0f;
            } else {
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
    float inv_l = rsqrt(max(1e-20f, dot(n, n)));
    n *= inv_l;
    nr = n.x;
    nz = n.y;
    c = dot(n, va);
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

    float alpha = c - nz * pz;
    float beta  = -nz * dz;
    float nr2   = nr * nr;

    float A = nr2 * ar - beta * beta;
    float B = nr2 * br - alpha * beta;
    float C = nr2 * r2 - alpha * alpha;

    float roots[2];
    int n_roots = 0;

    if (fabs(A) < 1e-9f * (1.0f + fabs(B) + fabs(C))) {
        if (fabs(B) > 1e-12f) {
            roots[n_roots++] = -C / (2.0f * B);
        }
    } else {
        float disc = B * B - A * C;
        if (disc >= 0.0f) {
            float sq = sqrt(disc);
            float q = (B >= 0.0f) ? -(B + sq) : -(B - sq);
            roots[n_roots++] = q / A;
            if (fabs(q) > 1e-12f) {
                roots[n_roots++] = C / q;
            }
        }
    }

    for (int i = 0; i < n_roots; ++i) {
        float u = roots[i];
        if (u < -1e-6f || u > u_max) continue;
        float u_clamped = max(0.0f, u);
        if (nr * (alpha + beta * u_clamped) < -1e-4f) continue;
        float r2_u = max(1e-12f, r2 + u_clamped * (2.0f * br + u_clamped * ar));
        float deriv = nr * (br + ar * u_clamped) * rsqrt(r2_u) + nz * dz;
        if (deriv < 0.0f && u_clamped < best) {
            best = u_clamped;
        }
    }
    return best;
}

inline float intersect_boundary_segment_entry(
    float pz, float r2, float br, float ar, float dz,
    float2 va, float2 vb, float nr, float nz, float c, float seg_len2, float u_max
) {
    float best = 1e30f;
    float roots[2];
    int n_roots = 0;

    if (fabs(nr) < 1e-7f) {
        float denom = nz * dz;
        if (denom > 1e-12f) {
            roots[n_roots++] = (c - nz * pz) / denom;
        }
    } else {
        float alpha = c - nz * pz;
        float beta  = -nz * dz;
        float nr2   = nr * nr;

        float A = nr2 * ar - beta * beta;
        float B = nr2 * br - alpha * beta;
        float C = nr2 * r2 - alpha * alpha;

        if (fabs(A) < 1e-9f * (1.0f + fabs(B) + fabs(C))) {
            if (fabs(B) > 1e-12f) {
                roots[n_roots++] = -C / (2.0f * B);
            }
        } else {
            float disc = B * B - A * C;
            if (disc >= 0.0f) {
                float sq = sqrt(disc);
                float q = (B >= 0.0f) ? -(B + sq) : -(B - sq);
                roots[n_roots++] = q / A;
                if (fabs(q) > 1e-12f) {
                    roots[n_roots++] = C / q;
                }
            }
        }
    }

    float2 seg = vb - va;
    float eps_s = 1e-4f * seg_len2;

    for (int i = 0; i < n_roots; ++i) {
        float u = roots[i];
        if (u <= 1e-7f || u > u_max) continue;
        if (fabs(nr) >= 1e-7f) {
            float alpha = c - nz * pz;
            float beta  = -nz * dz;
            if (nr * (alpha + beta * u) < -1e-4f) continue;
        }
        float r2_u = max(1e-12f, r2 + u * (2.0f * br + u * ar));
        float r_u = sqrt(r2_u);
        float deriv = nr * (br + ar * u) / r_u + nz * dz;
        if (deriv <= 0.0f) continue;

        float z_u = pz + dz * u;
        float proj = dot(float2(r_u, z_u) - va, seg);
        if (proj >= -eps_s && proj <= seg_len2 + eps_s && u < best) {
            best = u;
        }
    }
    return best;
}

inline int locate_point_2d(
    float r, float z,
    constant GPUParams &params,
    device const float2      *verts_2d,
    device const packed_int3 *tris_2d,
    device const uint        *grid_offsets,
    device const int         *grid_tris
) {
    if (r < params.mesh_r_min || r > params.mesh_r_max ||
        z < params.mesh_z_min || z > params.mesh_z_max) {
        return -1;
    }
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
        if (a >= -1e-5f && b >= -1e-5f && g >= -1e-5f) {
            return cand;
        }
    }
    return -1;
}

// ============================================================================
// Analytic 2D axisymmetric plasma integration (mono: 1 channel)
// tri_emiss[cur_tri] is volumetric radiance emissivity in W m^-3 sr^-1.
// ============================================================================
inline float integrate_axisymmetric_plasma_mono(
    float3 w_origin, float3 w_dir, float t_hit,
    constant GPUParams &params,
    device const float2      *verts_2d,
    device const packed_int3 *tris_2d,
    device const packed_int3 *nbrs_2d,
    device const float       *tri_emissivity,
    device const uint        *grid_offsets,
    device const int         *grid_tris,
    device const float4      *bedge_p01,
    device const float4      *bedge_nc,
    device const int         *bedge_tri,
    device const uint        *bgrid_offsets,
    device const int         *bgrid_edges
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
        return 0.0f;
    }
    if (t_end <= t_enter) return 0.0f;

    float bx0 = params.mesh_r_min;
    float bx1 = params.mesh_r_max;
    float by0 = params.mesh_z_min;
    float by1 = params.mesh_z_max;
    float bx0_sq = bx0 * bx0;
    float bx1_sq = bx1 * bx1;

    uint BG = params.bgrid_dim;
    float b_inv_gx = float(BG) / (bx1 - bx0);
    float b_inv_gy = float(BG) / (by1 - by0);
    float b_cell_dx = (bx1 - bx0) / float(BG);
    float b_cell_dy = (by1 - by0) / float(BG);

    float ar = pd.x * pd.x + pd.y * pd.y;
    float total_rad = 0.0f;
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
                float disc = br * br + ar * q;
                float sq = sqrt(max(0.0f, disc));
                float du = (br >= 0.0f) ? (q / (br + sq)) : ((-br + sq) / ar);
                t_cur += du + 1e-5f;
                jumped_to_aabb = true;
            } else if (r2 > bx1_sq) {
                if (ar <= 1e-12f || br >= 0.0f) break;
                float q = r2 - bx1_sq;
                float disc = br * br - ar * q;
                if (disc <= 0.0f) break;
                float du = q / (-br + sqrt(disc));
                t_cur += du + 1e-5f;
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

            t_cur += max(u_cell + 2e-5f, 2e-5f);
            if (t_cur < t_end - 1e-6f) {
                float3 pn = ps + t_cur * pd;
                cur_tri = locate_point_2d(sqrt(pn.x * pn.x + pn.y * pn.y), pn.z, params, verts_2d, tris_2d, grid_offsets, grid_tris);
            }
        }
    }

    return total_rad;
}

// ============================================================================
// Analytic 2D axisymmetric plasma integration (multi-channel: 1..16 channels)
// Single mesh walk accumulates all K channels simultaneously!
// ============================================================================
inline void integrate_axisymmetric_plasma_multi(
    float3 w_origin, float3 w_dir, float t_hit,
    constant GPUParams &params,
    device const float2      *verts_2d,
    device const packed_int3 *tris_2d,
    device const packed_int3 *nbrs_2d,
    device const float       *tri_emissivity,
    device const uint        *grid_offsets,
    device const int         *grid_tris,
    device const float4      *bedge_p01,
    device const float4      *bedge_nc,
    device const int         *bedge_tri,
    device const uint        *bgrid_offsets,
    device const int         *bgrid_edges,
    thread float             *seg_rad,
    uint                      n_ch
) {
    for (uint c = 0u; c < n_ch; ++c) seg_rad[c] = 0.0f;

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

    float bx0 = params.mesh_r_min;
    float bx1 = params.mesh_r_max;
    float by0 = params.mesh_z_min;
    float by1 = params.mesh_z_max;
    float bx0_sq = bx0 * bx0;
    float bx1_sq = bx1 * bx1;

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
                uint base = uint(cur_tri) * n_ch;
                for (uint c = 0u; c < n_ch; ++c) {
                    seg_rad[c] += u_exit * tri_emissivity[base + c];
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
                float disc = br * br + ar * q;
                float sq = sqrt(max(0.0f, disc));
                float du = (br >= 0.0f) ? (q / (br + sq)) : ((-br + sq) / ar);
                t_cur += du + 1e-5f;
                jumped_to_aabb = true;
            } else if (r2 > bx1_sq) {
                if (ar <= 1e-12f || br >= 0.0f) break;
                float q = r2 - bx1_sq;
                float disc = br * br - ar * q;
                if (disc <= 0.0f) break;
                float du = q / (-br + sqrt(disc));
                t_cur += du + 1e-5f;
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

            t_cur += max(u_cell + 2e-5f, 2e-5f);
            if (t_cur < t_end - 1e-6f) {
                float3 pn = ps + t_cur * pd;
                cur_tri = locate_point_2d(sqrt(pn.x * pn.x + pn.y * pn.y), pn.z, params, verts_2d, tris_2d, grid_offsets, grid_tris);
            }
        }
    }
}

// Shared surface-normal computation
inline void compute_hit_normals(
    InstanceInfo inst,
    MeshInfo mi,
    uint primitive_id,
    float2 bc,
    device const packed_float3 *verts_3d,
    device const packed_uint3  *tris_3d,
    device const packed_float3 *vnorms_3d,
    device const packed_uint3  *vnorm_tris,
    float3 wo,
    thread float3 &g_world,
    thread float3 &n_world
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
        float w0 = 1.0f - bc.x - bc.y;
        float3 interp = w0 * n0 + bc.x * n1 + bc.y * n2;
        float ilen = length(interp);
        if (ilen > 1e-8f) n_local = interp / ilen;
    }

    g_world = normalize(float3(
        dot(inst.nmat_row0.xyz, g_local),
        dot(inst.nmat_row1.xyz, g_local),
        dot(inst.nmat_row2.xyz, g_local)
    ));
    n_world = normalize(float3(
        dot(inst.nmat_row0.xyz, n_local),
        dot(inst.nmat_row1.xyz, n_local),
        dot(inst.nmat_row2.xyz, n_local)
    ));

    if (dot(g_world, wo) < 0.0f) g_world = -g_world;
    if (dot(n_world, wo) < 0.0f) n_world = -n_world;
}

// Trace a single mono path (n_channels == 1) and return accumulated radiance (W m^-2 sr^-1)
inline float trace_path_mono(
    float3 ray_origin, float3 ray_dir,
    instance_acceleration_structure accel,
    constant GPUParams              &params,
    device const InstanceInfo       *instances,
    device const MeshInfo           *meshes,
    device const packed_float3      *verts_3d,
    device const packed_uint3       *tris_3d,
    device const packed_float3      *vnorms_3d,
    device const packed_uint3       *vnorm_tris,
    device const MaterialInfo       *materials,
    device const float2             *nk_table,
    device const float2             *verts_2d,
    device const packed_int3        *tris_2d,
    device const packed_int3        *nbrs_2d,
    device const float              *tri_emiss,
    device const uint               *grid_off,
    device const int                *grid_tris,
    device const float4             *bedge_p01,
    device const float4             *bedge_nc,
    device const int                *bedge_tri,
    device const uint               *bgrid_off,
    device const int                *bgrid_edges,
    thread uint                     &rng,
    thread uint                     &ray_counter
) {
    intersector<triangle_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.force_opacity(forced_opacity::opaque);

    float throughput = 1.0f;
    float accum = 0.0f;

    for (uint depth = 0u; depth <= params.max_depth; ++depth) {
        ray_counter += 1u;

        if (depth >= params.extinction_min_depth) {
            if (depth >= params.max_depth || rand_uniform(rng) < params.extinction_prob) {
                break;
            }
            throughput /= (1.0f - params.extinction_prob);
        }

        ray r;
        r.origin = ray_origin;
        r.direction = ray_dir;
        r.min_distance = 1e-5f;
        r.max_distance = 1e6f;

        auto hit = inter.intersect(r, accel);
        bool hit_wall = (hit.type == intersection_type::triangle);
        float t_hit = hit_wall ? hit.distance : 1e6f;

        if (params.has_plasma) {
            float p_int = integrate_axisymmetric_plasma_mono(
                ray_origin, ray_dir, t_hit, params,
                verts_2d, tris_2d, nbrs_2d, tri_emiss, grid_off, grid_tris,
                bedge_p01, bedge_nc, bedge_tri, bgrid_off, bgrid_edges
            );
            accum += throughput * p_int;
        }

        if (!hit_wall) break;

        InstanceInfo inst = instances[hit.instance_id];
        MaterialInfo mat  = materials[inst.material_id];
        if (mat.type == MAT_ABSORBING) break;

        float3 wo = -ray_dir;
        float3 g_world, n_world;
        compute_hit_normals(
            inst, meshes[inst.mesh_id], hit.primitive_id, hit.triangle_barycentric_coord,
            verts_3d, tris_3d, vnorms_3d, vnorm_tris, wo, g_world, n_world
        );

        float3 hit_pt = ray_origin + hit.distance * ray_dir;
        ray_origin = hit_pt + max(1e-4f, 1e-5f * hit.distance) * g_world;

        float2 nk = nk_table[mat.nk_offset];

        if (mat.type == MAT_ROUGH_CONDUCTOR) {
            float3 T, B;
            build_orthonormal_basis(n_world, T, B);
            float3 i_loc = float3(dot(wo, T), dot(wo, B), dot(wo, n_world));
            if (i_loc.z <= 1e-6f) break;

            float e1 = rand_uniform(rng);
            float e2 = rand_uniform(rng);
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
            throughput *= ((G * ci) / max(1e-7f, i_loc.z * h_loc.z)) * fresnel_conductor(ci, nk.x, nk.y);
            ray_dir = normalize(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);

        } else if (mat.type == MAT_CONDUCTOR) {
            float ci = dot(wo, n_world);
            if (ci <= 1e-6f) break;
            throughput *= fresnel_conductor(ci, nk.x, nk.y);
            ray_dir = normalize(2.0f * ci * n_world - wo);

        } else if (mat.type == MAT_LAMBERT) {
            float3 T, B;
            build_orthonormal_basis(n_world, T, B);
            float e1 = rand_uniform(rng);
            float e2 = rand_uniform(rng);
            float r_disk = sqrt(e1);
            float phi = 2.0f * PI_F * e2;
            float3 o_loc = float3(r_disk * cos(phi), r_disk * sin(phi), sqrt(max(0.0f, 1.0f - e1)));
            throughput *= nk.x;
            ray_dir = normalize(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);
        }
    }
    return accum;
}

// Trace a single multi-channel path (1 <= n_channels <= 16)
inline void trace_path_multi(
    float3 ray_origin, float3 ray_dir,
    instance_acceleration_structure accel,
    constant GPUParams              &params,
    device const InstanceInfo       *instances,
    device const MeshInfo           *meshes,
    device const packed_float3      *verts_3d,
    device const packed_uint3       *tris_3d,
    device const packed_float3      *vnorms_3d,
    device const packed_uint3       *vnorm_tris,
    device const MaterialInfo       *materials,
    device const float2             *nk_table,
    device const float2             *verts_2d,
    device const packed_int3        *tris_2d,
    device const packed_int3        *nbrs_2d,
    device const float              *tri_emiss,
    device const uint               *grid_off,
    device const int                *grid_tris,
    device const float4             *bedge_p01,
    device const float4             *bedge_nc,
    device const int                *bedge_tri,
    device const uint               *bgrid_off,
    device const int                *bgrid_edges,
    thread uint                     &rng,
    thread uint                     &ray_counter,
    thread float                    *accum,
    uint                             n_ch
) {
    intersector<triangle_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.force_opacity(forced_opacity::opaque);

    float throughput[MAX_CHANNELS];
    float seg_rad[MAX_CHANNELS];
    for (uint c = 0u; c < n_ch; ++c) {
        throughput[c] = 1.0f;
        accum[c] = 0.0f;
    }

    for (uint depth = 0u; depth <= params.max_depth; ++depth) {
        ray_counter += 1u;

        if (depth >= params.extinction_min_depth) {
            if (depth >= params.max_depth || rand_uniform(rng) < params.extinction_prob) {
                break;
            }
            float rr_norm = 1.0f / (1.0f - params.extinction_prob);
            for (uint c = 0u; c < n_ch; ++c) throughput[c] *= rr_norm;
        }

        ray r;
        r.origin = ray_origin;
        r.direction = ray_dir;
        r.min_distance = 1e-5f;
        r.max_distance = 1e6f;

        auto hit = inter.intersect(r, accel);
        bool hit_wall = (hit.type == intersection_type::triangle);
        float t_hit = hit_wall ? hit.distance : 1e6f;

        if (params.has_plasma) {
            integrate_axisymmetric_plasma_multi(
                ray_origin, ray_dir, t_hit, params,
                verts_2d, tris_2d, nbrs_2d, tri_emiss, grid_off, grid_tris,
                bedge_p01, bedge_nc, bedge_tri, bgrid_off, bgrid_edges,
                seg_rad, n_ch
            );
            for (uint c = 0u; c < n_ch; ++c) {
                accum[c] += throughput[c] * seg_rad[c];
            }
        }

        if (!hit_wall) break;

        InstanceInfo inst = instances[hit.instance_id];
        MaterialInfo mat  = materials[inst.material_id];
        if (mat.type == MAT_ABSORBING) break;

        float3 wo = -ray_dir;
        float3 g_world, n_world;
        compute_hit_normals(
            inst, meshes[inst.mesh_id], hit.primitive_id, hit.triangle_barycentric_coord,
            verts_3d, tris_3d, vnorms_3d, vnorm_tris, wo, g_world, n_world
        );

        float3 hit_pt = ray_origin + hit.distance * ray_dir;
        ray_origin = hit_pt + max(1e-4f, 1e-5f * hit.distance) * g_world;

        if (mat.type == MAT_ROUGH_CONDUCTOR) {
            float3 T, B;
            build_orthonormal_basis(n_world, T, B);
            float3 i_loc = float3(dot(wo, T), dot(wo, B), dot(wo, n_world));
            if (i_loc.z <= 1e-6f) break;

            float e1 = rand_uniform(rng);
            float e2 = rand_uniform(rng);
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
            for (uint c = 0u; c < n_ch; ++c) {
                float2 nk = nk_table[mat.nk_offset + c];
                throughput[c] *= geom_w * fresnel_conductor(ci, nk.x, nk.y);
            }
            ray_dir = normalize(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);

        } else if (mat.type == MAT_CONDUCTOR) {
            float ci = dot(wo, n_world);
            if (ci <= 1e-6f) break;
            for (uint c = 0u; c < n_ch; ++c) {
                float2 nk = nk_table[mat.nk_offset + c];
                throughput[c] *= fresnel_conductor(ci, nk.x, nk.y);
            }
            ray_dir = normalize(2.0f * ci * n_world - wo);

        } else if (mat.type == MAT_LAMBERT) {
            float3 T, B;
            build_orthonormal_basis(n_world, T, B);
            float e1 = rand_uniform(rng);
            float e2 = rand_uniform(rng);
            float r_disk = sqrt(e1);
            float phi = 2.0f * PI_F * e2;
            float3 o_loc = float3(r_disk * cos(phi), r_disk * sin(phi), sqrt(max(0.0f, 1.0f - e1)));
            for (uint c = 0u; c < n_ch; ++c) {
                float2 nk = nk_table[mat.nk_offset + c];
                throughput[c] *= nk.x;
            }
            ray_dir = normalize(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);
        }
    }
}

// ============================================================================
// KERNEL 1: PinholeCamera MONO (n_channels == 1) — maximum GPU occupancy + Sobol QMC
// ============================================================================
kernel void render_pinhole_power_mono(
    instance_acceleration_structure accel        [[buffer(0)]],
    constant GPUParams              &params      [[buffer(1)]],
    device const InstanceInfo       *instances   [[buffer(2)]],
    device const MeshInfo           *meshes      [[buffer(3)]],
    device const packed_float3      *verts_3d    [[buffer(4)]],
    device const packed_uint3       *tris_3d     [[buffer(5)]],
    device const packed_float3      *vnorms_3d   [[buffer(6)]],
    device const packed_uint3       *vnorm_tris  [[buffer(7)]],
    device const MaterialInfo       *materials   [[buffer(8)]],
    device const float2             *nk_table    [[buffer(9)]],
    device const float              *chan_scale  [[buffer(10)]],
    device const float2             *verts_2d    [[buffer(11)]],
    device const packed_int3        *tris_2d     [[buffer(12)]],
    device const packed_int3        *nbrs_2d     [[buffer(13)]],
    device const float              *tri_emiss   [[buffer(14)]],
    device const uint               *grid_off    [[buffer(15)]],
    device const int                *grid_tris   [[buffer(16)]],
    device const float4             *bedge_p01   [[buffer(17)]],
    device const float4             *bedge_nc    [[buffer(18)]],
    device const int                *bedge_tri   [[buffer(19)]],
    device const uint               *bgrid_off   [[buffer(20)]],
    device const int                *bgrid_edges [[buffer(21)]],
    device float                    *out_sum     [[buffer(22)]],
    device float                    *out_sum2    [[buffer(23)]],
    device uint                     *out_rays    [[buffer(24)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.nx || gid.y >= params.ny) return;

    uint pix_idx = gid.x * params.ny + gid.y;
    uint qmc_seed = ((pix_idx + 1u) * 1664525u ^ (params.seed * 1013904223u)) | 1u;
    uint rng = (qmc_seed ^ (params.sample_offset * 374761393u)) | 1u;
    pcg_next(rng);

    float image_delta  = params.cam_up_delta.w;
    float pixel_x      = params.cam_origin_sx.w - image_delta * (float(gid.x) + 0.5f);
    float pixel_y      = params.cam_right_sy.w  - image_delta * (float(gid.y) + 0.5f);
    float3 cam_origin  = params.cam_origin_sx.xyz;
    float3 cam_right   = params.cam_right_sy.xyz;
    float3 cam_up      = params.cam_up_delta.xyz;
    float3 cam_forward = params.cam_fwd_sens.xyz;
    float  scale0      = chan_scale[0];

    float mean = 0.0f;
    float m2 = 0.0f;
    uint ray_counter = 0u;

    for (uint s = 0u; s < params.spp; ++s) {
        float2 q2 = sobol2_owen(params.sample_offset + s, qmc_seed);
        float dx = (q2.x - 0.5f) * image_delta + pixel_x;
        float dy = (q2.y - 0.5f) * image_delta + pixel_y;
        float inv_len = rsqrt(dx * dx + dy * dy + 1.0f);
        float dz = inv_len;
        float3 local_dir = float3(dx * inv_len, dy * inv_len, dz);
        float3 ray_dir = normalize(local_dir.x * cam_right + local_dir.y * cam_up + local_dir.z * cam_forward);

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
//   output_mode == 0: sum across channels -> 1 scalar per pixel (broadband bins)
//   output_mode == 1: independent Welford (mean, var) per channel -> n_ch per pixel
// ============================================================================
kernel void render_pinhole_power_multi(
    instance_acceleration_structure accel        [[buffer(0)]],
    constant GPUParams              &params      [[buffer(1)]],
    device const InstanceInfo       *instances   [[buffer(2)]],
    device const MeshInfo           *meshes      [[buffer(3)]],
    device const packed_float3      *verts_3d    [[buffer(4)]],
    device const packed_uint3       *tris_3d     [[buffer(5)]],
    device const packed_float3      *vnorms_3d   [[buffer(6)]],
    device const packed_uint3       *vnorm_tris  [[buffer(7)]],
    device const MaterialInfo       *materials   [[buffer(8)]],
    device const float2             *nk_table    [[buffer(9)]],
    device const float              *chan_scale  [[buffer(10)]],
    device const float2             *verts_2d    [[buffer(11)]],
    device const packed_int3        *tris_2d     [[buffer(12)]],
    device const packed_int3        *nbrs_2d     [[buffer(13)]],
    device const float              *tri_emiss   [[buffer(14)]],
    device const uint               *grid_off    [[buffer(15)]],
    device const int                *grid_tris   [[buffer(16)]],
    device const float4             *bedge_p01   [[buffer(17)]],
    device const float4             *bedge_nc    [[buffer(18)]],
    device const int                *bedge_tri   [[buffer(19)]],
    device const uint               *bgrid_off   [[buffer(20)]],
    device const int                *bgrid_edges [[buffer(21)]],
    device float                    *out_sum     [[buffer(22)]],
    device float                    *out_sum2    [[buffer(23)]],
    device uint                     *out_rays    [[buffer(24)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.nx || gid.y >= params.ny) return;

    uint pix_idx = gid.x * params.ny + gid.y;
    uint qmc_seed = ((pix_idx + 1u) * 1664525u ^ (params.seed * 1013904223u)) | 1u;
    uint rng = (qmc_seed ^ (params.sample_offset * 374761393u)) | 1u;
    pcg_next(rng);

    float image_delta  = params.cam_up_delta.w;
    float pixel_x      = params.cam_origin_sx.w - image_delta * (float(gid.x) + 0.5f);
    float pixel_y      = params.cam_right_sy.w  - image_delta * (float(gid.y) + 0.5f);
    float3 cam_origin  = params.cam_origin_sx.xyz;
    float3 cam_right   = params.cam_right_sy.xyz;
    float3 cam_up      = params.cam_up_delta.xyz;
    float3 cam_forward = params.cam_fwd_sens.xyz;

    uint n_ch = params.n_channels;
    uint n_out = (params.output_mode == 0u) ? 1u : n_ch;

    float mean[MAX_CHANNELS];
    float m2[MAX_CHANNELS];
    for (uint c = 0u; c < n_out; ++c) {
        mean[c] = 0.0f;
        m2[c] = 0.0f;
    }
    uint ray_counter = 0u;
    float accum[MAX_CHANNELS];

    for (uint s = 0u; s < params.spp; ++s) {
        float2 q2 = sobol2_owen(params.sample_offset + s, qmc_seed);
        float dx = (q2.x - 0.5f) * image_delta + pixel_x;
        float dy = (q2.y - 0.5f) * image_delta + pixel_y;
        float inv_len = rsqrt(dx * dx + dy * dy + 1.0f);
        float dz = inv_len;
        float3 local_dir = float3(dx * inv_len, dy * inv_len, dz);
        float3 ray_dir = normalize(local_dir.x * cam_right + local_dir.y * cam_up + local_dir.z * cam_forward);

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
            for (uint c = 0u; c < n_ch; ++c) sample_val += accum[c] * chan_scale[c];
            sample_val *= dz;
            float delta = sample_val - mean[0];
            mean[0] += delta / n_f;
            m2[0] += delta * (sample_val - mean[0]);
        } else {
            for (uint c = 0u; c < n_ch; ++c) {
                float sample_val = accum[c] * dz * chan_scale[c];
                float delta = sample_val - mean[c];
                mean[c] += delta / n_f;
                m2[c] += delta * (sample_val - mean[c]);
            }
        }
    }

    float inv_nm1 = (params.spp > 1u) ? (1.0f / float(params.spp - 1u)) : 0.0f;
    uint out_base = pix_idx * n_out;
    for (uint c = 0u; c < n_out; ++c) {
        out_sum[out_base + c]  = mean[c];
        out_sum2[out_base + c] = m2[c] * inv_nm1;
    }
    out_rays[pix_idx] = ray_counter;
}

// ============================================================================
// Helper: sample 0D observer (FibreOptic or SightLine) primary ray
// ============================================================================
inline void sample_observer0d_ray(
    constant GPUParams &params,
    uint sample_id,
    thread float3 &ray_origin,
    thread float3 &ray_dir,
    thread float &proj_weight
) {
    float3 obs_origin  = params.cam_origin_sx.xyz;
    float3 obs_right   = params.cam_right_sy.xyz;
    float3 obs_up      = params.cam_up_delta.xyz;
    float3 obs_forward = params.cam_fwd_sens.xyz;

    if (params.obs_type == OBS_FIBREOPTIC) {
        float radius  = params.cam_origin_sx.w;
        float cos_max = params.cam_right_sy.w;

        // Owen-scrambled 4D Sobol QMC for aperture disk + acceptance cone
        float4 q4 = sobol4_owen(sample_id, params.seed);
        float r_disk = radius * sqrt(q4.x);
        float phi_p  = 2.0f * PI_F * q4.y;
        float lx = r_disk * cos(phi_p);
        float ly = r_disk * sin(phi_p);

        float cos_t = 1.0f - q4.z * (1.0f - cos_max);
        float sin_t = sqrt(max(0.0f, 1.0f - cos_t * cos_t));
        float phi_d = 2.0f * PI_F * q4.w;
        float3 local_dir = float3(sin_t * cos(phi_d), sin_t * sin(phi_d), cos_t);

        ray_origin  = obs_origin + lx * obs_right + ly * obs_up;
        ray_dir     = normalize(local_dir.x * obs_right + local_dir.y * obs_up + local_dir.z * obs_forward);
        proj_weight = cos_t;
    } else {
        // SightLine
        ray_origin  = obs_origin;
        ray_dir     = normalize(obs_forward);
        proj_weight = 1.0f;
    }
}

// ============================================================================
// KERNEL 3: Observer0D (FibreOptic / SightLine) MONO — 1 thread per ray sample
// ============================================================================
kernel void render_observer0d_mono(
    instance_acceleration_structure accel        [[buffer(0)]],
    constant GPUParams              &params      [[buffer(1)]],
    device const InstanceInfo       *instances   [[buffer(2)]],
    device const MeshInfo           *meshes      [[buffer(3)]],
    device const packed_float3      *verts_3d    [[buffer(4)]],
    device const packed_uint3       *tris_3d     [[buffer(5)]],
    device const packed_float3      *vnorms_3d   [[buffer(6)]],
    device const packed_uint3       *vnorm_tris  [[buffer(7)]],
    device const MaterialInfo       *materials   [[buffer(8)]],
    device const float2             *nk_table    [[buffer(9)]],
    device const float              *chan_scale  [[buffer(10)]],
    device const float2             *verts_2d    [[buffer(11)]],
    device const packed_int3        *tris_2d     [[buffer(12)]],
    device const packed_int3        *nbrs_2d     [[buffer(13)]],
    device const float              *tri_emiss   [[buffer(14)]],
    device const uint               *grid_off    [[buffer(15)]],
    device const int                *grid_tris   [[buffer(16)]],
    device const float4             *bedge_p01   [[buffer(17)]],
    device const float4             *bedge_nc    [[buffer(18)]],
    device const int                *bedge_tri   [[buffer(19)]],
    device const uint               *bgrid_off   [[buffer(20)]],
    device const int                *bgrid_edges [[buffer(21)]],
    device float                    *out_samples [[buffer(22)]],
    device uint                     *out_rays    [[buffer(23)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= params.nx) return;

    uint sample_id = params.sample_offset + gid;
    uint rng = (sample_id + 1u) * 1664525u ^ (params.seed * 1013904223u) ^ 0x9e3779b9u;
    pcg_next(rng);

    float3 ray_origin, ray_dir;
    float proj_weight;
    sample_observer0d_ray(params, sample_id, ray_origin, ray_dir, proj_weight);

    uint ray_counter = 0u;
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
// KERNEL 4: Observer0D (FibreOptic / SightLine / Polychromator) MULTI
//   1 thread per ray sample, up to 16 simultaneous polychromator channels!
// ============================================================================
kernel void render_observer0d_multi(
    instance_acceleration_structure accel        [[buffer(0)]],
    constant GPUParams              &params      [[buffer(1)]],
    device const InstanceInfo       *instances   [[buffer(2)]],
    device const MeshInfo           *meshes      [[buffer(3)]],
    device const packed_float3      *verts_3d    [[buffer(4)]],
    device const packed_uint3       *tris_3d     [[buffer(5)]],
    device const packed_float3      *vnorms_3d   [[buffer(6)]],
    device const packed_uint3       *vnorm_tris  [[buffer(7)]],
    device const MaterialInfo       *materials   [[buffer(8)]],
    device const float2             *nk_table    [[buffer(9)]],
    device const float              *chan_scale  [[buffer(10)]],
    device const float2             *verts_2d    [[buffer(11)]],
    device const packed_int3        *tris_2d     [[buffer(12)]],
    device const packed_int3        *nbrs_2d     [[buffer(13)]],
    device const float              *tri_emiss   [[buffer(14)]],
    device const uint               *grid_off    [[buffer(15)]],
    device const int                *grid_tris   [[buffer(16)]],
    device const float4             *bedge_p01   [[buffer(17)]],
    device const float4             *bedge_nc    [[buffer(18)]],
    device const int                *bedge_tri   [[buffer(19)]],
    device const uint               *bgrid_off   [[buffer(20)]],
    device const int                *bgrid_edges [[buffer(21)]],
    device float                    *out_samples [[buffer(22)]],
    device uint                     *out_rays    [[buffer(23)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= params.nx) return;

    uint sample_id = params.sample_offset + gid;
    uint rng = (sample_id + 1u) * 1664525u ^ (params.seed * 1013904223u) ^ 0x9e3779b9u;
    pcg_next(rng);

    float3 ray_origin, ray_dir;
    float proj_weight;
    sample_observer0d_ray(params, sample_id, ray_origin, ray_dir, proj_weight);

    uint n_ch = params.n_channels;
    uint ray_counter = 0u;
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
        for (uint c = 0u; c < n_ch; ++c) total += accum[c] * chan_scale[c];
        out_samples[gid] = total * proj_weight;
    } else {
        uint out_base = gid * n_ch;
        for (uint c = 0u; c < n_ch; ++c) {
            out_samples[out_base + c] = accum[c] * proj_weight * chan_scale[c];
        }
    }
    out_rays[gid] = ray_counter;
}
