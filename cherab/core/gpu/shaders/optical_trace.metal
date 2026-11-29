#include <metal_stdlib>
using namespace metal;
using namespace metal::raytracing;

constant float PI_F                = 3.14159265358979323846f;
constant float INV_PI_F            = 0.31830988618379067154f;

constant uint MAT_ABSORBING        = 0;
constant uint MAT_ROUGH_CONDUCTOR  = 1;
constant uint MAT_CONDUCTOR        = 2;
constant uint MAT_LAMBERT          = 3;
constant uint MAT_DIELECTRIC       = 4;
constant uint MAT_UNIFORM_EMITTER  = 5;

struct OpticalParams {
    float4 cam_origin_sx;      // xyz = origin,  w = image_start_x
    float4 cam_right_sy;       // xyz = right,   w = image_start_y
    float4 cam_up_delta;       // xyz = up,      w = image_delta
    float4 cam_fwd_sens;       // xyz = forward, w = sensitivity

    uint   n_tasks;
    uint   cur_spp;
    uint   sample_offset;
    uint   max_depth;

    uint   extinction_min_depth;
    uint   importance_sampling;
    uint   n_imp_spheres;
    uint   seed;

    float  extinction_prob;
    float  important_path_weight;
    uint   slice_id;
    uint   pad0;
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

struct OpticalMaterialInfo {
    uint  type;
    uint  flags;    // bit 0: transmission_only (Dielectric)
    float p0;       // n / refl / n_int / emission*scale
    float p1;       // k / 0 / n_ext / 0
    float p2;       // roughness / 0 / transmission_per_m / 0
    float pad0;
    float pad1;
    float pad2;
};

struct ImportanceSphere {
    float4 center_rad;   // xyz = world center, w = radius
    float  norm_weight;  // importance / total_importance
    float  cdf;
    float  pad0;
    float  pad1;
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
constant uint SOBOL_V4[32] = {0x80000000u, 0x40000000u, 0x20000000u, 0xb0000000u, 0xf8000000u, 0xdc000000u, 0x7a000000u, 0x9d000000u, 0x5a800000u, 0x2fc00000u, 0xa1600000u, 0xf0b00000u, 0xda880000u, 0x6fc40000u, 0x81620000u, 0x40bb0000u, 0x22878000u, 0xb3c9c000u, 0xfb65a000u, 0xddb2d000u, 0x78022800u, 0x9c0b3c00u, 0x5a0fb600u, 0x2d0ddb00u, 0xa2878080u, 0xf3c9c040u, 0xdb65a020u, 0x6db2d0b0u, 0x800228f8u, 0x400b3cdcu, 0x200fb67au, 0xb00ddb9du};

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

inline float4 sobol5_owen_hero(uint idx, uint seed, thread uint &u_wl_out) {
    uint x0 = reverse_bits(idx);
    uint x1 = 0u, x2 = 0u, x3 = 0u, x4 = 0u;
    uint tmp = idx;
    for (uint b = 0u; tmp != 0u; ++b, tmp >>= 1u) {
        if (tmp & 1u) {
            x1 ^= SOBOL_V1[b];
            x2 ^= SOBOL_V2[b];
            x3 ^= SOBOL_V3[b];
            x4 ^= SOBOL_V4[b];
        }
    }
    u_wl_out = owen_scramble(x4, seed ^ 0x517cc1b7u);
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

inline float ggx_d(float hz, float r2) {
    float hz2 = hz * hz;
    float d = hz2 * (r2 - 1.0f) + 1.0f;
    return r2 / max(1e-12f, PI_F * d * d);
}

inline void build_orthonormal_basis(float3 n, thread float3 &t, thread float3 &b) {
    float3 up = (fabs(n.z) < 0.999f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    t = normalize(cross(up, n));
    b = cross(n, t);
}

inline void compute_outward_hit_geom(
    InstanceInfo inst, MeshInfo mi, uint instance_id, uint primitive_id, float2 bc,
    device const packed_float3 *verts_3d,
    device const packed_uint3  *tris_3d,
    device const packed_float3 *vnorms_3d,
    device const packed_uint3  *vnorm_tris,
    device const float4        *inst_tfs,
    thread float3 &hit_pt, thread float3 &g_out, thread float3 &n_out
) {
    uint3 tri = uint3(tris_3d[mi.tri_offset + primitive_id]);
    float3 v0 = float3(verts_3d[mi.vertex_offset + tri.x]);
    float3 v1 = float3(verts_3d[mi.vertex_offset + tri.y]);
    float3 v2 = float3(verts_3d[mi.vertex_offset + tri.z]);

    // Exact barycentric hit point on triangle plane (prevents float32 self-intersection on huge quads!)
    float3 p_local = (1.0f - bc.x - bc.y) * v0 + bc.x * v1 + bc.y * v2;
    uint tf_base = instance_id * 3u;
    float4 r0 = inst_tfs[tf_base + 0u];
    float4 r1 = inst_tfs[tf_base + 1u];
    float4 r2 = inst_tfs[tf_base + 2u];
    hit_pt = float3(
        dot(r0.xyz, p_local) + r0.w,
        dot(r1.xyz, p_local) + r1.w,
        dot(r2.xyz, p_local) + r2.w
    );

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
    g_out = normalize(float3(dot(inst.nmat_row0.xyz, g_local), dot(inst.nmat_row1.xyz, g_local), dot(inst.nmat_row2.xyz, g_local)));
    n_out = normalize(float3(dot(inst.nmat_row0.xyz, n_local), dot(inst.nmat_row1.xyz, n_local), dot(inst.nmat_row2.xyz, n_local)));
    if (dot(n_out, g_out) < 0.0f) n_out = -n_out;
}

// Raysect-exact ImportanceManager sampling (uniform cone toward bounding sphere)
inline float3 sample_importance_direction(
    float3 origin,
    device const ImportanceSphere *spheres,
    uint n_spheres,
    thread uint &rng
) {
    float u = rand_uniform(rng);
    uint idx = n_spheres - 1u;
    for (uint i = 0u; i < n_spheres; ++i) {
        if (u <= spheres[i].cdf) { idx = i; break; }
    }
    float4 cr = spheres[idx].center_rad;
    float3 f = cr.xyz - origin;
    float dist = length(f);
    if (dist <= cr.w || dist < 1e-9f) {
        // Inside sphere: uniform full sphere
        float z = 1.0f - 2.0f * rand_uniform(rng);
        float r = sqrt(max(0.0f, 1.0f - z * z));
        float phi = 2.0f * PI_F * rand_uniform(rng);
        return float3(r * cos(phi), r * sin(phi), z);
    }
    float inv_d = 1.0f / dist;
    f *= inv_d;
    float sin_a = min(1.0f, cr.w * inv_d);
    float cos_max = sqrt(max(0.0f, 1.0f - sin_a * sin_a));

    float cos_t = 1.0f - rand_uniform(rng) * (1.0f - cos_max);
    float sin_t = sqrt(max(0.0f, 1.0f - cos_t * cos_t));
    float phi = 2.0f * PI_F * rand_uniform(rng);

    float3 t_vec, b_vec;
    build_orthonormal_basis(f, t_vec, b_vec);
    return normalize((sin_t * cos(phi)) * t_vec + (sin_t * sin(phi)) * b_vec + cos_t * f);
}

// Raysect-exact ImportanceManager PDF
inline float eval_importance_pdf(
    float3 origin,
    float3 dir,
    device const ImportanceSphere *spheres,
    uint n_spheres
) {
    float pdf_all = 0.0f;
    for (uint i = 0u; i < n_spheres; ++i) {
        float4 cr = spheres[i].center_rad;
        float3 c = cr.xyz - origin;
        float dist = length(c);
        float solid_angle;
        if (dist <= cr.w || dist < 1e-9f) {
            solid_angle = 4.0f * PI_F;
        } else {
            float dot_u = dot(dir, c);
            if (dot_u <= 0.0f) continue;
            float inv_d = 1.0f / dist;
            float t = min(1.0f, cr.w * inv_d);
            float cos_max = sqrt(max(0.0f, 1.0f - t * t));
            if (dot_u * inv_d < cos_max) continue;
            solid_angle = 2.0f * PI_F * max(1e-12f, 1.0f - cos_max);
        }
        pdf_all += spheres[i].norm_weight / solid_angle;
    }
    return pdf_all;
}

// ============================================================================
// KERNEL: Monochromatic / Dispersive Optical PinholeCamera Path Tracer
//   Supports Dielectric (Snell + Fresnel + Beer-Lambert), UniformSurfaceEmitter,
//   Lambert, Conductor, RoughConductor, AbsorbingSurface, and ImportanceManager MIS.
//   Processes arbitrary active pixel task lists (full frame OR RGBAdaptiveSampler2D).
// ============================================================================
kernel void render_pinhole_optical_mono(
    instance_acceleration_structure  accel         [[buffer(0)]],
    constant OpticalParams          &params        [[buffer(1)]],
    device const InstanceInfo       *instances     [[buffer(2)]],
    device const MeshInfo           *meshes        [[buffer(3)]],
    device const packed_float3      *verts_3d      [[buffer(4)]],
    device const packed_uint3       *tris_3d       [[buffer(5)]],
    device const packed_float3      *vnorms_3d     [[buffer(6)]],
    device const packed_uint3       *vnorm_tris    [[buffer(7)]],
    device const OpticalMaterialInfo *materials    [[buffer(8)]],
    device const ImportanceSphere   *imp_spheres   [[buffer(9)]],
    device const uint2              *pixel_coords  [[buffer(10)]],
    device float                    *out_mean      [[buffer(11)]],
    device float                    *out_var       [[buffer(12)]],
    device uint                     *out_rays      [[buffer(13)]],
    device const float4             *inst_tfs      [[buffer(14)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= params.n_tasks) return;

    uint2 px = pixel_coords[tid];
    uint x = px.x;
    uint y = px.y;

    float3 cam_origin  = params.cam_origin_sx.xyz;
    float  start_x     = params.cam_origin_sx.w;
    float3 cam_right   = params.cam_right_sy.xyz;
    float  start_y     = params.cam_right_sy.w;
    float3 cam_up      = params.cam_up_delta.xyz;
    float  delta       = params.cam_up_delta.w;
    float3 cam_forward = params.cam_fwd_sens.xyz;

    float pixel_x = start_x - delta * (float(x) + 0.5f);
    float pixel_y = start_y - delta * (float(y) + 0.5f);
    float half_d  = 0.5f * delta;

    uint qmc_seed = (x * 1973u + y * 9277u + params.seed * 26699u + params.slice_id * 104729u) | 1u;
    uint rng = (qmc_seed ^ (params.sample_offset * 1013904223u)) | 1u;
    pcg_next(rng);

    intersector<triangle_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.force_opacity(forced_opacity::opaque);

    bool use_imp = (params.importance_sampling != 0u) && (params.n_imp_spheres > 0u) && (params.important_path_weight > 0.0f);
    float w_imp  = params.important_path_weight;

    float mean_acc = 0.0f;
    float m2_acc   = 0.0f;
    uint  done_samples = 0u;
    uint  next_sample  = 0u;
    uint  ray_counter  = 0u;

    bool   active = false;
    float3 ray_origin = float3(0.0f);
    float3 ray_dir    = float3(0.0f, 0.0f, 1.0f);
    float  throughput = 0.0f;
    float  sample_rad = 0.0f;
    uint   depth      = 0u;
    float2 qmc_b0     = float2(0.5f);

    // Stream-regenerating path loop + Owen-scrambled 4D Sobol QMC for primary & 1st bounce
    while (active || next_sample < params.cur_spp) {
        if (!active) {
            float4 q4 = sobol4_owen(params.sample_offset + next_sample, qmc_seed);
            float dx = (q4.x * delta - half_d) + pixel_x;
            float dy = (q4.y * delta - half_d) + pixel_y;
            qmc_b0   = q4.zw;
            float inv_len = rsqrt(dx * dx + dy * dy + 1.0f);
            float dz = inv_len;
            float3 local_dir = float3(dx * inv_len, dy * inv_len, dz);

            ray_origin = cam_origin;
            ray_dir    = normalize(local_dir.x * cam_right + local_dir.y * cam_up + local_dir.z * cam_forward);
            throughput = dz;  // PinholeCamera projection_weight = dz
            sample_rad = 0.0f;
            depth      = 0u;
            active     = true;
            next_sample += 1u;
        }

        ray_counter += 1u;
        bool terminated = false;

        if (depth >= params.extinction_min_depth) {
            if (depth >= params.max_depth || rand_uniform(rng) < params.extinction_prob) {
                terminated = true;
            } else {
                throughput *= 1.0f / (1.0f - params.extinction_prob);
            }
        }

        if (!terminated) {
            ray r;
            r.origin       = ray_origin;
            r.direction    = ray_dir;
            r.min_distance = 1e-6f;
            r.max_distance = 1e6f;

            auto hit = inter.intersect(r, accel);
            if (hit.type != intersection_type::triangle) {
                terminated = true;
            } else {
                InstanceInfo inst = instances[hit.instance_id];
                OpticalMaterialInfo mat = materials[inst.material_id];

                if (mat.type == MAT_ABSORBING) {
                    terminated = true;
                } else if (mat.type == MAT_UNIFORM_EMITTER) {
                    sample_rad += throughput * mat.p0;
                    terminated = true;
                } else {
                    float3 hit_pt, g_out, n_out;
                    compute_outward_hit_geom(
                        inst, meshes[inst.mesh_id], hit.instance_id, hit.primitive_id, hit.triangle_barycentric_coord,
                        verts_3d, tris_3d, vnorms_3d, vnorm_tris, inst_tfs, hit_pt, g_out, n_out
                    );

                    float t_hit = hit.distance;
                    float eps = max(2e-6f, 2e-6f * (fabs(hit_pt.x) + fabs(hit_pt.y) + fabs(hit_pt.z)));

                    if (mat.type == MAT_DIELECTRIC) {
                        float c1 = -dot(n_out, ray_dir);
                        float n1, n2;
                        if (c1 < 0.0f) {
                            if (mat.p2 < 0.999999f) {
                                throughput *= pow(max(1e-7f, mat.p2), t_hit);
                            }
                            n1 = mat.p0;
                            n2 = mat.p1;
                        } else {
                            n1 = mat.p1;
                            n2 = mat.p0;
                        }

                        float gamma = n1 / n2;
                        float c2s   = 1.0f - (gamma * gamma) * (1.0f - c1 * c1);
                        float3 outside_pt = hit_pt + eps * g_out;
                        float3 inside_pt  = hit_pt - eps * g_out;

                        bool trans_only = ((mat.flags & 1u) != 0u);
                        if (c2s <= 0.0f) {
                            if (trans_only) {
                                terminated = true;
                            } else {
                                ray_dir    = normalize(ray_dir + (2.0f * c1) * n_out);
                                ray_origin = (c1 < 0.0f) ? inside_pt : outside_pt;
                            }
                        } else {
                            float sq   = sqrt(c2s);
                            float temp = (c1 < 0.0f) ? (gamma * c1 + sq) : (gamma * c1 - sq);
                            float3 transmitted = normalize(gamma * ray_dir + temp * n_out);
                            float ct = -dot(n_out, transmitted);

                            float d1 = n1 * c1 + n2 * ct;
                            float d2 = n1 * ct + n2 * c1;
                            float rs = (fabs(d1) > 1e-12f) ? ((n1 * c1 - n2 * ct) / d1) : 1.0f;
                            float rp = (fabs(d2) > 1e-12f) ? ((n1 * ct - n2 * c1) / d2) : 1.0f;
                            float refl = 0.5f * (rs * rs + rp * rp);
                            float trans_prob = 1.0f - refl;

                            if (trans_only || rand_uniform(rng) < trans_prob) {
                                ray_dir    = transmitted;
                                ray_origin = (c1 < 0.0f) ? outside_pt : inside_pt;
                            } else {
                                ray_dir    = normalize(ray_dir + (2.0f * c1) * n_out);
                                ray_origin = (c1 < 0.0f) ? inside_pt : outside_pt;
                            }
                        }
                    } else {
                        float3 wo = -ray_dir;
                        float3 g_world = (dot(g_out, wo) < 0.0f) ? -g_out : g_out;
                        float3 n_world = (dot(n_out, wo) < 0.0f) ? -n_out : n_out;
                        ray_origin = hit_pt + eps * g_world;

                        if (mat.type == MAT_LAMBERT) {
                            float3 T, B;
                            build_orthonormal_basis(n_world, T, B);
                            float3 w_out;
                            if (use_imp) {
                                if (rand_uniform(rng) < w_imp) {
                                    w_out = sample_importance_direction(hit_pt, imp_spheres, params.n_imp_spheres, rng);
                                } else {
                                    float e1 = (depth == 0u) ? qmc_b0.x : rand_uniform(rng);
                                    float e2 = (depth == 0u) ? qmc_b0.y : rand_uniform(rng);
                                    float r_d = sqrt(e1), phi = 2.0f * PI_F * e2;
                                    float3 o_loc = float3(r_d * cos(phi), r_d * sin(phi), sqrt(max(0.0f, 1.0f - e1)));
                                    w_out = normalize(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);
                                }
                                float cos_o = dot(w_out, n_world);
                                if (cos_o <= 1e-7f) {
                                    terminated = true;
                                } else {
                                    float pdf_bsdf = cos_o * INV_PI_F;
                                    float pdf_imp  = eval_importance_pdf(hit_pt, w_out, imp_spheres, params.n_imp_spheres);
                                    float pdf = w_imp * pdf_imp + (1.0f - w_imp) * pdf_bsdf;
                                    throughput *= mat.p0 * (pdf_bsdf / max(1e-12f, pdf));
                                }
                            } else {
                                float e1 = (depth == 0u) ? qmc_b0.x : rand_uniform(rng);
                                float e2 = (depth == 0u) ? qmc_b0.y : rand_uniform(rng);
                                float r_d = sqrt(e1), phi = 2.0f * PI_F * e2;
                                float3 o_loc = float3(r_d * cos(phi), r_d * sin(phi), sqrt(max(0.0f, 1.0f - e1)));
                                w_out = normalize(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);
                                throughput *= mat.p0;
                            }
                            ray_dir = w_out;

                        } else if (mat.type == MAT_CONDUCTOR) {
                            float ci = dot(wo, n_world);
                            if (ci <= 1e-6f) {
                                terminated = true;
                            } else {
                                throughput *= fresnel_conductor(ci, mat.p0, mat.p1);
                                ray_dir = normalize(2.0f * ci * n_world - wo);
                            }

                        } else if (mat.type == MAT_ROUGH_CONDUCTOR) {
                            float3 T, B;
                            build_orthonormal_basis(n_world, T, B);
                            float3 i_loc = float3(dot(wo, T), dot(wo, B), dot(wo, n_world));
                            if (i_loc.z <= 1e-6f) {
                                terminated = true;
                            } else {
                                float rough = mat.p2;
                                float r2 = rough * rough;
                                if (use_imp) {
                                    float3 w_out, o_loc;
                                    if (rand_uniform(rng) < w_imp) {
                                        w_out = sample_importance_direction(hit_pt, imp_spheres, params.n_imp_spheres, rng);
                                        o_loc = float3(dot(w_out, T), dot(w_out, B), dot(w_out, n_world));
                                    } else {
                                        float e1 = rand_uniform(rng), e2 = rand_uniform(rng);
                                        float theta = atan(rough * sqrt(e1 / max(1e-7f, 1.0f - e1)));
                                        float phi = 2.0f * PI_F * e2;
                                        float sin_t = sin(theta);
                                        float3 h_loc = float3(cos(phi) * sin_t, sin(phi) * sin_t, cos(theta));
                                        o_loc = 2.0f * dot(i_loc, h_loc) * h_loc - i_loc;
                                        w_out = normalize(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);
                                    }
                                    if (o_loc.z <= 1e-6f) {
                                        terminated = true;
                                    } else {
                                        float3 h_sum = i_loc + o_loc;
                                        float hlen = length(h_sum);
                                        float3 h_loc = (hlen > 1e-7f) ? (h_sum / hlen) : float3(0.0f);
                                        if (hlen <= 1e-7f || h_loc.z <= 1e-6f) {
                                            terminated = true;
                                        } else {
                                            float odoth = fabs(dot(o_loc, h_loc));
                                            float D = ggx_d(h_loc.z, r2);
                                            float G = smith_g1_ggx(i_loc.z, r2) * smith_g1_ggx(o_loc.z, r2);
                                            float F = fresnel_conductor(odoth, mat.p0, mat.p1);
                                            float pdf_bsdf = (D * h_loc.z) / max(1e-12f, 4.0f * odoth);
                                            float pdf_imp  = eval_importance_pdf(hit_pt, w_out, imp_spheres, params.n_imp_spheres);
                                            float pdf = w_imp * pdf_imp + (1.0f - w_imp) * pdf_bsdf;
                                            throughput *= ((F * G * D) / max(1e-12f, 4.0f * i_loc.z)) / max(1e-12f, pdf);
                                            ray_dir = w_out;
                                        }
                                    }
                                } else {
                                    float e1 = rand_uniform(rng), e2 = rand_uniform(rng);
                                    float theta = atan(rough * sqrt(e1 / max(1e-7f, 1.0f - e1)));
                                    float phi = 2.0f * PI_F * e2;
                                    float sin_t = sin(theta);
                                    float3 h_loc = float3(cos(phi) * sin_t, sin(phi) * sin_t, cos(theta));
                                    float idoth = dot(i_loc, h_loc);
                                    float3 o_loc = 2.0f * idoth * h_loc - i_loc;
                                    if (o_loc.z <= 1e-6f) {
                                        terminated = true;
                                    } else {
                                        float G = smith_g1_ggx(i_loc.z, r2) * smith_g1_ggx(o_loc.z, r2);
                                        float ci = fabs(dot(o_loc, h_loc));
                                        float geom_w = (G * ci) / max(1e-7f, i_loc.z * h_loc.z);
                                        throughput *= geom_w * fresnel_conductor(ci, mat.p0, mat.p1);
                                        ray_dir = normalize(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);
                                    }
                                }
                            }
                        }
                    }

                    if (!terminated && throughput <= 0.0f) terminated = true;
                }
            }
        }

        if (terminated || depth >= params.max_depth) {
            done_samples += 1u;
            float n_f = float(done_samples);
            float delta_w = sample_rad - mean_acc;
            mean_acc += delta_w / n_f;
            m2_acc   += delta_w * (sample_rad - mean_acc);
            active = false;
        } else {
            depth += 1u;
        }
    }

    out_mean[tid] = mean_acc;
    out_var[tid]  = (params.cur_spp > 1u) ? (m2_acc / float(params.cur_spp - 1u)) : 0.0f;
    out_rays[tid] = ray_counter;
}

// ============================================================================
// KERNEL: 4-Bin Hero-Wavelength Spectral Optical PinholeCamera Path Tracer
//   Traces 4 stratified wavelengths in a float4 bundle along shared geometry,
//   collapsing unbiasedly to hero wavelength b0 on dispersive Dielectric hits
//   (Wilkie et al., EGSR 2014). Outputs direct CIE XYZ (mean, variance).
// ============================================================================
struct OpticalHeroParams {
    float4 cam_origin_sx;      // xyz = origin,  w = image_start_x
    float4 cam_right_sy;       // xyz = right,   w = image_start_y
    float4 cam_up_delta;       // xyz = up,      w = image_delta
    float4 cam_fwd_sens;       // xyz = forward, w = sensitivity

    uint   n_tasks;
    uint   cur_spp;
    uint   sample_offset;
    uint   max_depth;

    uint   extinction_min_depth;
    uint   importance_sampling;
    uint   n_imp_spheres;
    uint   seed;

    float  extinction_prob;
    float  important_path_weight;
    uint   n_bins;
    uint   pad0;

    uint4  bin_offsets;        // (0, n_bins/4, n_bins/2, (3*n_bins)/4)
};

kernel void render_pinhole_optical_hero4(
    instance_acceleration_structure  accel           [[buffer(0)]],
    constant OpticalHeroParams      &params          [[buffer(1)]],
    device const InstanceInfo       *instances       [[buffer(2)]],
    device const MeshInfo           *meshes          [[buffer(3)]],
    device const packed_float3      *verts_3d        [[buffer(4)]],
    device const packed_uint3       *tris_3d         [[buffer(5)]],
    device const packed_float3      *vnorms_3d       [[buffer(6)]],
    device const packed_uint3       *vnorm_tris      [[buffer(7)]],
    device const uint2              *mat_meta        [[buffer(8)]],
    device const float4             *mat_spec_params [[buffer(9)]],
    device const float4             *xyz_weights     [[buffer(10)]],
    device const ImportanceSphere   *imp_spheres     [[buffer(11)]],
    device const uint2              *pixel_coords    [[buffer(12)]],
    device packed_float3            *out_mean_xyz    [[buffer(13)]],
    device packed_float3            *out_var_xyz     [[buffer(14)]],
    device uint                     *out_rays        [[buffer(15)]],
    device const float4             *inst_tfs        [[buffer(16)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= params.n_tasks) return;

    uint2 px = pixel_coords[tid];
    uint x = px.x;
    uint y = px.y;

    float3 cam_origin  = params.cam_origin_sx.xyz;
    float  start_x     = params.cam_origin_sx.w;
    float3 cam_right   = params.cam_right_sy.xyz;
    float  start_y     = params.cam_right_sy.w;
    float3 cam_up      = params.cam_up_delta.xyz;
    float  delta       = params.cam_up_delta.w;
    float3 cam_forward = params.cam_fwd_sens.xyz;

    float pixel_x = start_x - delta * (float(x) + 0.5f);
    float pixel_y = start_y - delta * (float(y) + 0.5f);
    float half_d  = 0.5f * delta;

    uint qmc_seed = (x * 1973u + y * 9277u + params.seed * 26699u + 7919u) | 1u;
    uint rng = (qmc_seed ^ (params.sample_offset * 1013904223u)) | 1u;
    pcg_next(rng);

    intersector<triangle_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.force_opacity(forced_opacity::opaque);

    bool use_imp = (params.importance_sampling != 0u) && (params.n_imp_spheres > 0u) && (params.important_path_weight > 0.0f);
    float w_imp  = params.important_path_weight;
    uint  n_bins = params.n_bins;
    float init_bundle_w = float(n_bins) * 0.25f;

    float3 mean_acc = float3(0.0f);
    float3 m2_acc   = float3(0.0f);
    uint   done_samples = 0u;
    uint   next_sample  = 0u;
    uint   ray_counter  = 0u;

    bool   active         = false;
    bool   hero_collapsed = false;
    float3 ray_origin     = float3(0.0f);
    float3 ray_dir        = float3(0.0f, 0.0f, 1.0f);
    float4 throughput     = float4(0.0f);
    float3 sample_xyz     = float3(0.0f);
    uint   depth          = 0u;
    uint   b0             = 0u;
    float2 qmc_b0         = float2(0.5f);

    while (active || next_sample < params.cur_spp) {
        if (!active) {
            uint sample_id = params.sample_offset + next_sample;
            uint u_wl = 0u;
            float4 q4 = sobol5_owen_hero(sample_id, qmc_seed, u_wl);
            b0 = mulhi(u_wl, n_bins);

            float dx = (q4.x * delta - half_d) + pixel_x;
            float dy = (q4.y * delta - half_d) + pixel_y;
            qmc_b0   = q4.zw;
            float inv_len = rsqrt(dx * dx + dy * dy + 1.0f);
            float dz = inv_len;
            float3 local_dir = float3(dx * inv_len, dy * inv_len, dz);

            ray_origin     = cam_origin;
            ray_dir        = normalize(local_dir.x * cam_right + local_dir.y * cam_up + local_dir.z * cam_forward);
            throughput     = float4(dz * init_bundle_w);
            sample_xyz     = float3(0.0f);
            depth          = 0u;
            hero_collapsed = false;
            active         = true;
            next_sample   += 1u;
        }

        ray_counter += 1u;
        bool terminated = false;

        if (depth >= params.extinction_min_depth) {
            if (depth >= params.max_depth || rand_uniform(rng) < params.extinction_prob) {
                terminated = true;
            } else {
                throughput *= 1.0f / (1.0f - params.extinction_prob);
            }
        }

        if (!terminated) {
            ray r;
            r.origin       = ray_origin;
            r.direction    = ray_dir;
            r.min_distance = 1e-6f;
            r.max_distance = 1e6f;

            auto hit = inter.intersect(r, accel);
            if (hit.type != intersection_type::triangle) {
                terminated = true;
            } else {
                InstanceInfo inst = instances[hit.instance_id];
                uint2 meta   = mat_meta[inst.material_id];
                uint  mtype  = meta.x;
                uint  mflags = meta.y;
                uint  mbase  = inst.material_id * n_bins;
                float4 m0    = mat_spec_params[mbase + b0];

                if (mtype == MAT_ABSORBING) {
                    terminated = true;
                } else if (mtype == MAT_UNIFORM_EMITTER) {
                    sample_xyz += (throughput.x * m0.x) * xyz_weights[b0].xyz;
                    if (!hero_collapsed) {
                        uint b1 = b0 + params.bin_offsets.y; if (b1 >= n_bins) b1 -= n_bins;
                        uint b2 = b0 + params.bin_offsets.z; if (b2 >= n_bins) b2 -= n_bins;
                        uint b3 = b0 + params.bin_offsets.w; if (b3 >= n_bins) b3 -= n_bins;
                        sample_xyz += (throughput.y * mat_spec_params[mbase + b1].x) * xyz_weights[b1].xyz
                                    + (throughput.z * mat_spec_params[mbase + b2].x) * xyz_weights[b2].xyz
                                    + (throughput.w * mat_spec_params[mbase + b3].x) * xyz_weights[b3].xyz;
                    }
                    terminated = true;
                } else {
                    float3 hit_pt, g_out, n_out;
                    compute_outward_hit_geom(
                        inst, meshes[inst.mesh_id], hit.instance_id, hit.primitive_id, hit.triangle_barycentric_coord,
                        verts_3d, tris_3d, vnorms_3d, vnorm_tris, inst_tfs, hit_pt, g_out, n_out
                    );

                    float t_hit = hit.distance;
                    float eps = max(2e-6f, 2e-6f * (fabs(hit_pt.x) + fabs(hit_pt.y) + fabs(hit_pt.z)));

                    if (mtype == MAT_DIELECTRIC) {
                        float4 m1 = float4(0.0f), m2 = float4(0.0f), m3 = float4(0.0f);
                        if (!hero_collapsed) {
                            uint b1 = b0 + params.bin_offsets.y; if (b1 >= n_bins) b1 -= n_bins;
                            uint b2 = b0 + params.bin_offsets.z; if (b2 >= n_bins) b2 -= n_bins;
                            uint b3 = b0 + params.bin_offsets.w; if (b3 >= n_bins) b3 -= n_bins;
                            m1 = mat_spec_params[mbase + b1];
                            m2 = mat_spec_params[mbase + b2];
                            m3 = mat_spec_params[mbase + b3];
                            bool disp = (fabs(m1.x - m0.x) > 1e-6f) ||
                                        (fabs(m2.x - m0.x) > 1e-6f) ||
                                        (fabs(m3.x - m0.x) > 1e-6f) ||
                                        (fabs(m1.y - m0.y) > 1e-6f) ||
                                        (fabs(m2.y - m0.y) > 1e-6f) ||
                                        (fabs(m3.y - m0.y) > 1e-6f);
                            if (disp) {
                                throughput = float4(throughput.x * 4.0f, 0.0f, 0.0f, 0.0f);
                                hero_collapsed = true;
                            }
                        }

                        float c1 = -dot(n_out, ray_dir);
                        float n1, n2;
                        if (c1 < 0.0f) {
                            if (hero_collapsed) {
                                if (m0.z < 0.999999f) {
                                    throughput.x *= pow(max(1e-7f, m0.z), t_hit);
                                }
                            } else {
                                float4 tr4 = float4(m0.z, m1.z, m2.z, m3.z);
                                if (min(min(tr4.x, tr4.y), min(tr4.z, tr4.w)) < 0.999999f) {
                                    throughput *= pow(max(float4(1e-7f), tr4), float4(t_hit));
                                }
                            }
                            n1 = m0.x;
                            n2 = m0.y;
                        } else {
                            n1 = m0.y;
                            n2 = m0.x;
                        }

                        float gamma = n1 / n2;
                        float c2s   = 1.0f - (gamma * gamma) * (1.0f - c1 * c1);
                        float3 outside_pt = hit_pt + eps * g_out;
                        float3 inside_pt  = hit_pt - eps * g_out;

                        bool trans_only = ((mflags & 1u) != 0u);
                        if (c2s <= 0.0f) {
                            if (trans_only) {
                                terminated = true;
                            } else {
                                ray_dir    = normalize(ray_dir + (2.0f * c1) * n_out);
                                ray_origin = (c1 < 0.0f) ? inside_pt : outside_pt;
                            }
                        } else {
                            float sq   = sqrt(c2s);
                            float temp = (c1 < 0.0f) ? (gamma * c1 + sq) : (gamma * c1 - sq);
                            float3 transmitted = normalize(gamma * ray_dir + temp * n_out);
                            float ct = -dot(n_out, transmitted);

                            float d1 = n1 * c1 + n2 * ct;
                            float d2 = n1 * ct + n2 * c1;
                            float rs = (fabs(d1) > 1e-12f) ? ((n1 * c1 - n2 * ct) / d1) : 1.0f;
                            float rp = (fabs(d2) > 1e-12f) ? ((n1 * ct - n2 * c1) / d2) : 1.0f;
                            float refl = 0.5f * (rs * rs + rp * rp);
                            float trans_prob = 1.0f - refl;

                            if (trans_only || rand_uniform(rng) < trans_prob) {
                                ray_dir    = transmitted;
                                ray_origin = (c1 < 0.0f) ? outside_pt : inside_pt;
                            } else {
                                ray_dir    = normalize(ray_dir + (2.0f * c1) * n_out);
                                ray_origin = (c1 < 0.0f) ? inside_pt : outside_pt;
                            }
                        }
                    } else {
                        float3 wo = -ray_dir;
                        float3 g_world = (dot(g_out, wo) < 0.0f) ? -g_out : g_out;
                        float3 n_world = (dot(n_out, wo) < 0.0f) ? -n_out : n_out;
                        ray_origin = hit_pt + eps * g_world;

                        if (mtype == MAT_LAMBERT) {
                            float3 T, B;
                            build_orthonormal_basis(n_world, T, B);
                            float3 w_out;
                            float mis_w = 1.0f;
                            if (use_imp) {
                                if (rand_uniform(rng) < w_imp) {
                                    w_out = sample_importance_direction(hit_pt, imp_spheres, params.n_imp_spheres, rng);
                                } else {
                                    float e1 = (depth == 0u) ? qmc_b0.x : rand_uniform(rng);
                                    float e2 = (depth == 0u) ? qmc_b0.y : rand_uniform(rng);
                                    float r_d = sqrt(e1), phi = 2.0f * PI_F * e2;
                                    float3 o_loc = float3(r_d * cos(phi), r_d * sin(phi), sqrt(max(0.0f, 1.0f - e1)));
                                    w_out = normalize(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);
                                }
                                float cos_o = dot(w_out, n_world);
                                if (cos_o <= 1e-7f) {
                                    terminated = true;
                                } else {
                                    float pdf_bsdf = cos_o * INV_PI_F;
                                    float pdf_imp  = eval_importance_pdf(hit_pt, w_out, imp_spheres, params.n_imp_spheres);
                                    float pdf = w_imp * pdf_imp + (1.0f - w_imp) * pdf_bsdf;
                                    mis_w = pdf_bsdf / max(1e-12f, pdf);
                                }
                            } else {
                                float e1 = (depth == 0u) ? qmc_b0.x : rand_uniform(rng);
                                float e2 = (depth == 0u) ? qmc_b0.y : rand_uniform(rng);
                                float r_d = sqrt(e1), phi = 2.0f * PI_F * e2;
                                float3 o_loc = float3(r_d * cos(phi), r_d * sin(phi), sqrt(max(0.0f, 1.0f - e1)));
                                w_out = normalize(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);
                            }
                            if (!terminated) {
                                if (hero_collapsed) {
                                    throughput.x *= m0.x * mis_w;
                                } else {
                                    uint b1 = b0 + params.bin_offsets.y; if (b1 >= n_bins) b1 -= n_bins;
                                    uint b2 = b0 + params.bin_offsets.z; if (b2 >= n_bins) b2 -= n_bins;
                                    uint b3 = b0 + params.bin_offsets.w; if (b3 >= n_bins) b3 -= n_bins;
                                    float4 alb = float4(
                                        m0.x,
                                        mat_spec_params[mbase + b1].x,
                                        mat_spec_params[mbase + b2].x,
                                        mat_spec_params[mbase + b3].x
                                    );
                                    throughput *= alb * mis_w;
                                }
                                ray_dir = w_out;
                            }

                        } else if (mtype == MAT_CONDUCTOR) {
                            float ci = dot(wo, n_world);
                            if (ci <= 1e-6f) {
                                terminated = true;
                            } else {
                                float f0 = fresnel_conductor(ci, m0.x, m0.y);
                                if (hero_collapsed) {
                                    throughput.x *= f0;
                                } else {
                                    uint b1 = b0 + params.bin_offsets.y; if (b1 >= n_bins) b1 -= n_bins;
                                    uint b2 = b0 + params.bin_offsets.z; if (b2 >= n_bins) b2 -= n_bins;
                                    uint b3 = b0 + params.bin_offsets.w; if (b3 >= n_bins) b3 -= n_bins;
                                    float4 m1 = mat_spec_params[mbase + b1];
                                    float4 m2 = mat_spec_params[mbase + b2];
                                    float4 m3 = mat_spec_params[mbase + b3];
                                    throughput *= float4(
                                        f0,
                                        fresnel_conductor(ci, m1.x, m1.y),
                                        fresnel_conductor(ci, m2.x, m2.y),
                                        fresnel_conductor(ci, m3.x, m3.y)
                                    );
                                }
                                ray_dir = normalize(2.0f * ci * n_world - wo);
                            }

                        } else if (mtype == MAT_ROUGH_CONDUCTOR) {
                            float3 T, B;
                            build_orthonormal_basis(n_world, T, B);
                            float3 i_loc = float3(dot(wo, T), dot(wo, B), dot(wo, n_world));
                            if (i_loc.z <= 1e-6f) {
                                terminated = true;
                            } else {
                                float rough = m0.z;
                                float r2 = rough * rough;
                                float geom_w = 0.0f;
                                float ci_f = 0.0f;
                                float3 w_out = float3(0.0f);
                                if (use_imp) {
                                    float3 o_loc;
                                    if (rand_uniform(rng) < w_imp) {
                                        w_out = sample_importance_direction(hit_pt, imp_spheres, params.n_imp_spheres, rng);
                                        o_loc = float3(dot(w_out, T), dot(w_out, B), dot(w_out, n_world));
                                    } else {
                                        float e1 = rand_uniform(rng), e2 = rand_uniform(rng);
                                        float theta = atan(rough * sqrt(e1 / max(1e-7f, 1.0f - e1)));
                                        float phi = 2.0f * PI_F * e2;
                                        float sin_t = sin(theta);
                                        float3 h_loc = float3(cos(phi) * sin_t, sin(phi) * sin_t, cos(theta));
                                        o_loc = 2.0f * dot(i_loc, h_loc) * h_loc - i_loc;
                                        w_out = normalize(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);
                                    }
                                    if (o_loc.z <= 1e-6f) {
                                        terminated = true;
                                    } else {
                                        float3 h_sum = i_loc + o_loc;
                                        float hlen = length(h_sum);
                                        float3 h_loc = (hlen > 1e-7f) ? (h_sum / hlen) : float3(0.0f);
                                        if (hlen <= 1e-7f || h_loc.z <= 1e-6f) {
                                            terminated = true;
                                        } else {
                                            ci_f = fabs(dot(o_loc, h_loc));
                                            float D = ggx_d(h_loc.z, r2);
                                            float G = smith_g1_ggx(i_loc.z, r2) * smith_g1_ggx(o_loc.z, r2);
                                            float pdf_bsdf = (D * h_loc.z) / max(1e-12f, 4.0f * ci_f);
                                            float pdf_imp  = eval_importance_pdf(hit_pt, w_out, imp_spheres, params.n_imp_spheres);
                                            float pdf = w_imp * pdf_imp + (1.0f - w_imp) * pdf_bsdf;
                                            geom_w = ((G * D) / max(1e-12f, 4.0f * i_loc.z)) / max(1e-12f, pdf);
                                        }
                                    }
                                } else {
                                    float e1 = rand_uniform(rng), e2 = rand_uniform(rng);
                                    float theta = atan(rough * sqrt(e1 / max(1e-7f, 1.0f - e1)));
                                    float phi = 2.0f * PI_F * e2;
                                    float sin_t = sin(theta);
                                    float3 h_loc = float3(cos(phi) * sin_t, sin(phi) * sin_t, cos(theta));
                                    float idoth = dot(i_loc, h_loc);
                                    float3 o_loc = 2.0f * idoth * h_loc - i_loc;
                                    if (o_loc.z <= 1e-6f) {
                                        terminated = true;
                                    } else {
                                        float G = smith_g1_ggx(i_loc.z, r2) * smith_g1_ggx(o_loc.z, r2);
                                        ci_f = fabs(dot(o_loc, h_loc));
                                        geom_w = (G * ci_f) / max(1e-7f, i_loc.z * h_loc.z);
                                        w_out = normalize(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);
                                    }
                                }
                                if (!terminated) {
                                    float f0 = fresnel_conductor(ci_f, m0.x, m0.y);
                                    if (hero_collapsed) {
                                        throughput.x *= geom_w * f0;
                                    } else {
                                        uint b1 = b0 + params.bin_offsets.y; if (b1 >= n_bins) b1 -= n_bins;
                                        uint b2 = b0 + params.bin_offsets.z; if (b2 >= n_bins) b2 -= n_bins;
                                        uint b3 = b0 + params.bin_offsets.w; if (b3 >= n_bins) b3 -= n_bins;
                                        float4 m1 = mat_spec_params[mbase + b1];
                                        float4 m2 = mat_spec_params[mbase + b2];
                                        float4 m3 = mat_spec_params[mbase + b3];
                                        throughput *= geom_w * float4(
                                            f0,
                                            fresnel_conductor(ci_f, m1.x, m1.y),
                                            fresnel_conductor(ci_f, m2.x, m2.y),
                                            fresnel_conductor(ci_f, m3.x, m3.y)
                                        );
                                    }
                                    ray_dir = w_out;
                                }
                            }
                        }
                    }

                    float max_thr = hero_collapsed
                        ? throughput.x
                        : max(max(throughput.x, throughput.y), max(throughput.z, throughput.w));
                    if (!terminated && max_thr <= 0.0f) terminated = true;
                }
            }
        }

        if (terminated || depth >= params.max_depth) {
            done_samples += 1u;
            float n_f = float(done_samples);
            float3 delta_w = sample_xyz - mean_acc;
            mean_acc += delta_w / n_f;
            m2_acc   += delta_w * (sample_xyz - mean_acc);
            active = false;
        } else {
            depth += 1u;
        }
    }

    out_mean_xyz[tid] = mean_acc;
    out_var_xyz[tid]  = (params.cur_spp > 1u) ? (m2_acc / float(params.cur_spp - 1u)) : float3(0.0f);
    out_rays[tid]     = ray_counter;
}
