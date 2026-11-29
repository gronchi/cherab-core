#pragma once

#include "cuda_bvh.cuh"
#include "cuda_math.cuh"

namespace cherab_cuda {

CUDA_D inline void compute_outward_hit_geom(
    const InstanceInfo &inst,
    const MeshInfo     &mi,
    uint32_t            instance_id,
    uint32_t            primitive_id,
    float2              bc,
    const float3       *verts_3d,
    const uint3        *tris_3d,
    const float3       *vnorms_3d,
    const uint3        *vnorm_tris,
    const float4       *inst_tfs,
    float3             &hit_pt,
    float3             &g_out,
    float3             &n_out
) {
    uint3 tri = tris_3d[mi.tri_offset + primitive_id];
    float3 v0 = verts_3d[mi.vertex_offset + tri.x];
    float3 v1 = verts_3d[mi.vertex_offset + tri.y];
    float3 v2 = verts_3d[mi.vertex_offset + tri.z];

    float3 p_local = (1.0f - bc.x - bc.y) * v0 + bc.x * v1 + bc.y * v2;
    uint32_t tf_base = instance_id * 3u;
    float4 r0 = inst_tfs[tf_base + 0u];
    float4 r1 = inst_tfs[tf_base + 1u];
    float4 r2 = inst_tfs[tf_base + 2u];
    hit_pt = make_f3(
        dot3(f4_xyz(r0), p_local) + r0.w,
        dot3(f4_xyz(r1), p_local) + r1.w,
        dot3(f4_xyz(r2), p_local) + r2.w
    );

    float3 g_local = normalize3(cross3(v1 - v0, v2 - v0));
    float3 n_local = g_local;
    if (inst.smoothing && inst.has_vnormals) {
        uint3 ntri = vnorm_tris[mi.vnorm_tri_offset + primitive_id];
        float3 n0 = vnorms_3d[mi.vnorm_offset + ntri.x];
        float3 n1 = vnorms_3d[mi.vnorm_offset + ntri.y];
        float3 n2 = vnorms_3d[mi.vnorm_offset + ntri.z];
        float3 interp = (1.0f - bc.x - bc.y) * n0 + bc.x * n1 + bc.y * n2;
        float ilen = length3(interp);
        if (ilen > 1e-8f) n_local = interp / ilen;
    }
    g_out = normalize3(make_f3(
        dot3(f4_xyz(inst.nmat_row0), g_local),
        dot3(f4_xyz(inst.nmat_row1), g_local),
        dot3(f4_xyz(inst.nmat_row2), g_local)
    ));
    n_out = normalize3(make_f3(
        dot3(f4_xyz(inst.nmat_row0), n_local),
        dot3(f4_xyz(inst.nmat_row1), n_local),
        dot3(f4_xyz(inst.nmat_row2), n_local)
    ));
    if (dot3(n_out, g_out) < 0.0f) n_out = -n_out;
}

CUDA_D inline float3 sample_importance_direction(
    float3 origin,
    const ImportanceSphere *spheres,
    uint32_t n_spheres,
    uint32_t &rng
) {
    float u = rand_uniform(rng);
    uint32_t idx = n_spheres - 1u;
    for (uint32_t i = 0u; i < n_spheres; ++i) {
        if (u <= spheres[i].cdf) { idx = i; break; }
    }
    float4 cr = spheres[idx].center_rad;
    float3 f = f4_xyz(cr) - origin;
    float dist = length3(f);
    if (dist <= cr.w || dist < 1e-9f) {
        float z = 1.0f - 2.0f * rand_uniform(rng);
        float r = sqrtf(fmax_f(0.0f, 1.0f - z * z));
        float phi = 2.0f * PI_F * rand_uniform(rng);
        return make_f3(r * cosf(phi), r * sinf(phi), z);
    }
    float inv_d = 1.0f / dist;
    f *= inv_d;
    float sin_a = fmin_f(1.0f, cr.w * inv_d);
    float cos_max = sqrtf(fmax_f(0.0f, 1.0f - sin_a * sin_a));

    float cos_t = 1.0f - rand_uniform(rng) * (1.0f - cos_max);
    float sin_t = sqrtf(fmax_f(0.0f, 1.0f - cos_t * cos_t));
    float phi = 2.0f * PI_F * rand_uniform(rng);

    float3 t_vec, b_vec;
    build_orthonormal_basis(f, t_vec, b_vec);
    return normalize3((sin_t * cosf(phi)) * t_vec + (sin_t * sinf(phi)) * b_vec + cos_t * f);
}

CUDA_D inline float eval_importance_pdf(
    float3 origin,
    float3 dir,
    const ImportanceSphere *spheres,
    uint32_t n_spheres
) {
    float pdf_all = 0.0f;
    for (uint32_t i = 0u; i < n_spheres; ++i) {
        float4 cr = spheres[i].center_rad;
        float3 c = f4_xyz(cr) - origin;
        float dist = length3(c);
        float solid_angle;
        if (dist <= cr.w || dist < 1e-9f) {
            solid_angle = 4.0f * PI_F;
        } else {
            float dot_u = dot3(dir, c);
            if (dot_u <= 0.0f) continue;
            float inv_d = 1.0f / dist;
            float t = fmin_f(1.0f, cr.w * inv_d);
            float cos_max = sqrtf(fmax_f(0.0f, 1.0f - t * t));
            if (dot_u * inv_d < cos_max) continue;
            solid_angle = 2.0f * PI_F * fmax_f(1e-12f, 1.0f - cos_max);
        }
        pdf_all += spheres[i].norm_weight / solid_angle;
    }
    return pdf_all;
}

// ============================================================================
// KERNEL: Monochromatic / Dispersive Optical PinholeCamera Path Tracer
// ============================================================================
__global__ void render_pinhole_optical_mono(
    BVHAccelView               accel,
    OpticalParams              params,
    const InstanceInfo        *instances,
    const MeshInfo            *meshes,
    const float3              *verts_3d,
    const uint3               *tris_3d,
    const float3              *vnorms_3d,
    const uint3               *vnorm_tris,
    const OpticalMaterialInfo *materials,
    const ImportanceSphere    *imp_spheres,
    const uint2               *pixel_coords,
    float                     *out_mean,
    float                     *out_var,
    uint32_t                  *out_rays,
    const float4              *inst_tfs
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= params.n_tasks) return;

    uint2 px = pixel_coords[tid];
    uint32_t x = px.x;
    uint32_t y = px.y;

    float3 cam_origin  = f4_xyz(params.cam_origin_sx);
    float  start_x     = params.cam_origin_sx.w;
    float3 cam_right   = f4_xyz(params.cam_right_sy);
    float  start_y     = params.cam_right_sy.w;
    float3 cam_up      = f4_xyz(params.cam_up_delta);
    float  delta       = params.cam_up_delta.w;
    float3 cam_forward = f4_xyz(params.cam_fwd_sens);

    float pixel_x = start_x - delta * (float(x) + 0.5f);
    float pixel_y = start_y - delta * (float(y) + 0.5f);
    float half_d  = 0.5f * delta;

    uint32_t qmc_seed = (x * 1973u + y * 9277u + params.seed * 26699u + params.slice_id * 104729u) | 1u;
    uint32_t rng = (qmc_seed ^ (params.sample_offset * 1013904223u)) | 1u;
    pcg_next(rng);

    bool use_imp = (params.importance_sampling != 0u) && (params.n_imp_spheres > 0u) && (params.important_path_weight > 0.0f);
    float w_imp  = params.important_path_weight;

    float mean_acc = 0.0f;
    float m2_acc   = 0.0f;
    uint32_t done_samples = 0u;
    uint32_t next_sample  = 0u;
    uint32_t ray_counter  = 0u;

    bool   active = false;
    float3 ray_origin = make_f3(0.0f);
    float3 ray_dir    = make_f3(0.0f, 0.0f, 1.0f);
    float  throughput = 0.0f;
    float  sample_rad = 0.0f;
    uint32_t depth    = 0u;
    float2 qmc_b0     = make_f2(0.5f);

    while (active || next_sample < params.cur_spp) {
        if (!active) {
            float4 q4 = sobol4_owen(params.sample_offset + next_sample, qmc_seed);
            float dx = (q4.x * delta - half_d) + pixel_x;
            float dy = (q4.y * delta - half_d) + pixel_y;
            qmc_b0   = f4_zw(q4);
            float inv_len = rsqrt_f(dx * dx + dy * dy + 1.0f);
            float dz = inv_len;
            float3 local_dir = make_f3(dx * inv_len, dy * inv_len, dz);

            ray_origin = cam_origin;
            ray_dir    = normalize3(local_dir.x * cam_right + local_dir.y * cam_up + local_dir.z * cam_forward);
            throughput = dz;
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
            RayHit hit = intersect_tlas(accel, ray_origin, ray_dir, 1e-6f, 1e6f);
            if (!hit.hit) {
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
                        inst, meshes[inst.mesh_id], hit.instance_id, hit.primitive_id, hit.bc,
                        verts_3d, tris_3d, vnorms_3d, vnorm_tris, inst_tfs, hit_pt, g_out, n_out
                    );

                    float t_hit = hit.distance;
                    float eps = fmax_f(2e-6f, 2e-6f * (fabsf(hit_pt.x) + fabsf(hit_pt.y) + fabsf(hit_pt.z)));

                    if (mat.type == MAT_DIELECTRIC) {
                        float c1 = -dot3(n_out, ray_dir);
                        float n1, n2;
                        if (c1 < 0.0f) {
                            if (mat.p2 < 0.999999f) {
                                throughput *= powf(fmax_f(1e-7f, mat.p2), t_hit);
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
                                ray_dir    = normalize3(ray_dir + (2.0f * c1) * n_out);
                                ray_origin = (c1 < 0.0f) ? inside_pt : outside_pt;
                            }
                        } else {
                            float sq   = sqrtf(c2s);
                            float temp = (c1 < 0.0f) ? (gamma * c1 + sq) : (gamma * c1 - sq);
                            float3 transmitted = normalize3(gamma * ray_dir + temp * n_out);
                            float ct = -dot3(n_out, transmitted);

                            float d1 = n1 * c1 + n2 * ct;
                            float d2 = n1 * ct + n2 * c1;
                            float rs = (fabsf(d1) > 1e-12f) ? ((n1 * c1 - n2 * ct) / d1) : 1.0f;
                            float rp = (fabsf(d2) > 1e-12f) ? ((n1 * ct - n2 * c1) / d2) : 1.0f;
                            float refl = 0.5f * (rs * rs + rp * rp);
                            float trans_prob = 1.0f - refl;

                            if (trans_only || rand_uniform(rng) < trans_prob) {
                                ray_dir    = transmitted;
                                ray_origin = (c1 < 0.0f) ? outside_pt : inside_pt;
                            } else {
                                ray_dir    = normalize3(ray_dir + (2.0f * c1) * n_out);
                                ray_origin = (c1 < 0.0f) ? inside_pt : outside_pt;
                            }
                        }
                    } else {
                        float3 wo = -ray_dir;
                        float3 g_world = (dot3(g_out, wo) < 0.0f) ? -g_out : g_out;
                        float3 n_world = (dot3(n_out, wo) < 0.0f) ? -n_out : n_out;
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
                                    float r_d = sqrtf(e1), phi = 2.0f * PI_F * e2;
                                    float3 o_loc = make_f3(r_d * cosf(phi), r_d * sinf(phi), sqrtf(fmax_f(0.0f, 1.0f - e1)));
                                    w_out = normalize3(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);
                                }
                                float cos_o = dot3(w_out, n_world);
                                if (cos_o <= 1e-7f) {
                                    terminated = true;
                                } else {
                                    float pdf_bsdf = cos_o * INV_PI_F;
                                    float pdf_imp  = eval_importance_pdf(hit_pt, w_out, imp_spheres, params.n_imp_spheres);
                                    float pdf = w_imp * pdf_imp + (1.0f - w_imp) * pdf_bsdf;
                                    throughput *= mat.p0 * (pdf_bsdf / fmax_f(1e-12f, pdf));
                                }
                            } else {
                                float e1 = (depth == 0u) ? qmc_b0.x : rand_uniform(rng);
                                float e2 = (depth == 0u) ? qmc_b0.y : rand_uniform(rng);
                                float r_d = sqrtf(e1), phi = 2.0f * PI_F * e2;
                                float3 o_loc = make_f3(r_d * cosf(phi), r_d * sinf(phi), sqrtf(fmax_f(0.0f, 1.0f - e1)));
                                w_out = normalize3(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);
                                throughput *= mat.p0;
                            }
                            ray_dir = w_out;

                        } else if (mat.type == MAT_CONDUCTOR) {
                            float ci = dot3(wo, n_world);
                            if (ci <= 1e-6f) {
                                terminated = true;
                            } else {
                                throughput *= fresnel_conductor(ci, mat.p0, mat.p1);
                                ray_dir = normalize3(2.0f * ci * n_world - wo);
                            }

                        } else if (mat.type == MAT_ROUGH_CONDUCTOR) {
                            float3 T, B;
                            build_orthonormal_basis(n_world, T, B);
                            float3 i_loc = make_f3(dot3(wo, T), dot3(wo, B), dot3(wo, n_world));
                            if (i_loc.z <= 1e-6f) {
                                terminated = true;
                            } else {
                                float rough = mat.p2;
                                float r2 = rough * rough;
                                if (use_imp) {
                                    float3 w_out, o_loc;
                                    if (rand_uniform(rng) < w_imp) {
                                        w_out = sample_importance_direction(hit_pt, imp_spheres, params.n_imp_spheres, rng);
                                        o_loc = make_f3(dot3(w_out, T), dot3(w_out, B), dot3(w_out, n_world));
                                    } else {
                                        float e1 = rand_uniform(rng), e2 = rand_uniform(rng);
                                        float theta = atanf(rough * sqrtf(e1 / fmax_f(1e-7f, 1.0f - e1)));
                                        float phi = 2.0f * PI_F * e2;
                                        float sin_t = sinf(theta);
                                        float3 h_loc = make_f3(cosf(phi) * sin_t, sinf(phi) * sin_t, cosf(theta));
                                        o_loc = 2.0f * dot3(i_loc, h_loc) * h_loc - i_loc;
                                        w_out = normalize3(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);
                                    }
                                    if (o_loc.z <= 1e-6f) {
                                        terminated = true;
                                    } else {
                                        float3 h_sum = i_loc + o_loc;
                                        float hlen = length3(h_sum);
                                        float3 h_loc = (hlen > 1e-7f) ? (h_sum / hlen) : make_f3(0.0f);
                                        if (hlen <= 1e-7f || h_loc.z <= 1e-6f) {
                                            terminated = true;
                                        } else {
                                            float odoth = fabsf(dot3(o_loc, h_loc));
                                            float D = ggx_d(h_loc.z, r2);
                                            float G = smith_g1_ggx(i_loc.z, r2) * smith_g1_ggx(o_loc.z, r2);
                                            float F = fresnel_conductor(odoth, mat.p0, mat.p1);
                                            float pdf_bsdf = (D * h_loc.z) / fmax_f(1e-12f, 4.0f * odoth);
                                            float pdf_imp  = eval_importance_pdf(hit_pt, w_out, imp_spheres, params.n_imp_spheres);
                                            float pdf = w_imp * pdf_imp + (1.0f - w_imp) * pdf_bsdf;
                                            throughput *= ((F * G * D) / fmax_f(1e-12f, 4.0f * i_loc.z)) / fmax_f(1e-12f, pdf);
                                            ray_dir = w_out;
                                        }
                                    }
                                } else {
                                    float e1 = rand_uniform(rng), e2 = rand_uniform(rng);
                                    float theta = atanf(rough * sqrtf(e1 / fmax_f(1e-7f, 1.0f - e1)));
                                    float phi = 2.0f * PI_F * e2;
                                    float sin_t = sinf(theta);
                                    float3 h_loc = make_f3(cosf(phi) * sin_t, sinf(phi) * sin_t, cosf(theta));
                                    float idoth = dot3(i_loc, h_loc);
                                    float3 o_loc = 2.0f * idoth * h_loc - i_loc;
                                    if (o_loc.z <= 1e-6f) {
                                        terminated = true;
                                    } else {
                                        float G = smith_g1_ggx(i_loc.z, r2) * smith_g1_ggx(o_loc.z, r2);
                                        float ci = fabsf(dot3(o_loc, h_loc));
                                        float geom_w = (G * ci) / fmax_f(1e-7f, i_loc.z * h_loc.z);
                                        throughput *= geom_w * fresnel_conductor(ci, mat.p0, mat.p1);
                                        ray_dir = normalize3(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);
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
// ============================================================================
__global__ void render_pinhole_optical_hero4(
    BVHAccelView            accel,
    OpticalHeroParams       params,
    const InstanceInfo     *instances,
    const MeshInfo         *meshes,
    const float3           *verts_3d,
    const uint3            *tris_3d,
    const float3           *vnorms_3d,
    const uint3            *vnorm_tris,
    const uint2            *mat_meta,
    const float4           *mat_spec_params,
    const float4           *xyz_weights,
    const ImportanceSphere *imp_spheres,
    const uint2            *pixel_coords,
    float3                 *out_mean_xyz,
    float3                 *out_var_xyz,
    uint32_t               *out_rays,
    const float4           *inst_tfs
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= params.n_tasks) return;

    uint2 px = pixel_coords[tid];
    uint32_t x = px.x;
    uint32_t y = px.y;

    float3 cam_origin  = f4_xyz(params.cam_origin_sx);
    float  start_x     = params.cam_origin_sx.w;
    float3 cam_right   = f4_xyz(params.cam_right_sy);
    float  start_y     = params.cam_right_sy.w;
    float3 cam_up      = f4_xyz(params.cam_up_delta);
    float  delta       = params.cam_up_delta.w;
    float3 cam_forward = f4_xyz(params.cam_fwd_sens);

    float pixel_x = start_x - delta * (float(x) + 0.5f);
    float pixel_y = start_y - delta * (float(y) + 0.5f);
    float half_d  = 0.5f * delta;

    uint32_t qmc_seed = (x * 1973u + y * 9277u + params.seed * 26699u + 7919u) | 1u;
    uint32_t rng = (qmc_seed ^ (params.sample_offset * 1013904223u)) | 1u;
    pcg_next(rng);

    bool use_imp = (params.importance_sampling != 0u) && (params.n_imp_spheres > 0u) && (params.important_path_weight > 0.0f);
    float w_imp  = params.important_path_weight;
    uint32_t n_bins = params.n_bins;
    float init_bundle_w = float(n_bins) * 0.25f;

    float3 mean_acc = make_f3(0.0f);
    float3 m2_acc   = make_f3(0.0f);
    uint32_t done_samples = 0u;
    uint32_t next_sample  = 0u;
    uint32_t ray_counter  = 0u;

    bool     active         = false;
    bool     hero_collapsed = false;
    float3   ray_origin     = make_f3(0.0f);
    float3   ray_dir        = make_f3(0.0f, 0.0f, 1.0f);
    float4   throughput     = make_f4(0.0f);
    float3   sample_xyz     = make_f3(0.0f);
    uint32_t depth          = 0u;
    uint32_t b0             = 0u;
    float2   qmc_b0         = make_f2(0.5f);

    while (active || next_sample < params.cur_spp) {
        if (!active) {
            uint32_t sample_id = params.sample_offset + next_sample;
            uint32_t u_wl = 0u;
            float4 q4 = sobol5_owen_hero(sample_id, qmc_seed, u_wl);
            b0 = mulhi32(u_wl, n_bins);

            float dx = (q4.x * delta - half_d) + pixel_x;
            float dy = (q4.y * delta - half_d) + pixel_y;
            qmc_b0   = f4_zw(q4);
            float inv_len = rsqrt_f(dx * dx + dy * dy + 1.0f);
            float dz = inv_len;
            float3 local_dir = make_f3(dx * inv_len, dy * inv_len, dz);

            ray_origin     = cam_origin;
            ray_dir        = normalize3(local_dir.x * cam_right + local_dir.y * cam_up + local_dir.z * cam_forward);
            throughput     = make_f4(dz * init_bundle_w);
            sample_xyz     = make_f3(0.0f);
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
            RayHit hit = intersect_tlas(accel, ray_origin, ray_dir, 1e-6f, 1e6f);
            if (!hit.hit) {
                terminated = true;
            } else {
                InstanceInfo inst = instances[hit.instance_id];
                uint2 meta   = mat_meta[inst.material_id];
                uint32_t mtype  = meta.x;
                uint32_t mflags = meta.y;
                uint32_t mbase  = inst.material_id * n_bins;
                float4 m0       = mat_spec_params[mbase + b0];

                if (mtype == MAT_ABSORBING) {
                    terminated = true;
                } else if (mtype == MAT_UNIFORM_EMITTER) {
                    sample_xyz += (throughput.x * m0.x) * f4_xyz(xyz_weights[b0]);
                    if (!hero_collapsed) {
                        uint32_t b1 = b0 + params.bin_offsets.y; if (b1 >= n_bins) b1 -= n_bins;
                        uint32_t b2 = b0 + params.bin_offsets.z; if (b2 >= n_bins) b2 -= n_bins;
                        uint32_t b3 = b0 + params.bin_offsets.w; if (b3 >= n_bins) b3 -= n_bins;
                        sample_xyz += (throughput.y * mat_spec_params[mbase + b1].x) * f4_xyz(xyz_weights[b1])
                                    + (throughput.z * mat_spec_params[mbase + b2].x) * f4_xyz(xyz_weights[b2])
                                    + (throughput.w * mat_spec_params[mbase + b3].x) * f4_xyz(xyz_weights[b3]);
                    }
                    terminated = true;
                } else {
                    float3 hit_pt, g_out, n_out;
                    compute_outward_hit_geom(
                        inst, meshes[inst.mesh_id], hit.instance_id, hit.primitive_id, hit.bc,
                        verts_3d, tris_3d, vnorms_3d, vnorm_tris, inst_tfs, hit_pt, g_out, n_out
                    );

                    float t_hit = hit.distance;
                    float eps = fmax_f(2e-6f, 2e-6f * (fabsf(hit_pt.x) + fabsf(hit_pt.y) + fabsf(hit_pt.z)));

                    if (mtype == MAT_DIELECTRIC) {
                        float4 m1 = make_f4(0.0f), m2 = make_f4(0.0f), m3 = make_f4(0.0f);
                        if (!hero_collapsed) {
                            uint32_t b1 = b0 + params.bin_offsets.y; if (b1 >= n_bins) b1 -= n_bins;
                            uint32_t b2 = b0 + params.bin_offsets.z; if (b2 >= n_bins) b2 -= n_bins;
                            uint32_t b3 = b0 + params.bin_offsets.w; if (b3 >= n_bins) b3 -= n_bins;
                            m1 = mat_spec_params[mbase + b1];
                            m2 = mat_spec_params[mbase + b2];
                            m3 = mat_spec_params[mbase + b3];
                            bool disp = (fabsf(m1.x - m0.x) > 1e-6f) ||
                                        (fabsf(m2.x - m0.x) > 1e-6f) ||
                                        (fabsf(m3.x - m0.x) > 1e-6f) ||
                                        (fabsf(m1.y - m0.y) > 1e-6f) ||
                                        (fabsf(m2.y - m0.y) > 1e-6f) ||
                                        (fabsf(m3.y - m0.y) > 1e-6f);
                            if (disp) {
                                throughput = make_f4(throughput.x * 4.0f, 0.0f, 0.0f, 0.0f);
                                hero_collapsed = true;
                            }
                        }

                        float c1 = -dot3(n_out, ray_dir);
                        float n1, n2;
                        if (c1 < 0.0f) {
                            if (hero_collapsed) {
                                if (m0.z < 0.999999f) {
                                    throughput.x *= powf(fmax_f(1e-7f, m0.z), t_hit);
                                }
                            } else {
                                float min_tr = fmin_f(fmin_f(m0.z, m1.z), fmin_f(m2.z, m3.z));
                                if (min_tr < 0.999999f) {
                                    throughput.x *= powf(fmax_f(1e-7f, m0.z), t_hit);
                                    throughput.y *= powf(fmax_f(1e-7f, m1.z), t_hit);
                                    throughput.z *= powf(fmax_f(1e-7f, m2.z), t_hit);
                                    throughput.w *= powf(fmax_f(1e-7f, m3.z), t_hit);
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
                                ray_dir    = normalize3(ray_dir + (2.0f * c1) * n_out);
                                ray_origin = (c1 < 0.0f) ? inside_pt : outside_pt;
                            }
                        } else {
                            float sq   = sqrtf(c2s);
                            float temp = (c1 < 0.0f) ? (gamma * c1 + sq) : (gamma * c1 - sq);
                            float3 transmitted = normalize3(gamma * ray_dir + temp * n_out);
                            float ct = -dot3(n_out, transmitted);

                            float d1 = n1 * c1 + n2 * ct;
                            float d2 = n1 * ct + n2 * c1;
                            float rs = (fabsf(d1) > 1e-12f) ? ((n1 * c1 - n2 * ct) / d1) : 1.0f;
                            float rp = (fabsf(d2) > 1e-12f) ? ((n1 * ct - n2 * c1) / d2) : 1.0f;
                            float refl = 0.5f * (rs * rs + rp * rp);
                            float trans_prob = 1.0f - refl;

                            if (trans_only || rand_uniform(rng) < trans_prob) {
                                ray_dir    = transmitted;
                                ray_origin = (c1 < 0.0f) ? outside_pt : inside_pt;
                            } else {
                                ray_dir    = normalize3(ray_dir + (2.0f * c1) * n_out);
                                ray_origin = (c1 < 0.0f) ? inside_pt : outside_pt;
                            }
                        }
                    } else {
                        float3 wo = -ray_dir;
                        float3 g_world = (dot3(g_out, wo) < 0.0f) ? -g_out : g_out;
                        float3 n_world = (dot3(n_out, wo) < 0.0f) ? -n_out : n_out;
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
                                    float r_d = sqrtf(e1), phi = 2.0f * PI_F * e2;
                                    float3 o_loc = make_f3(r_d * cosf(phi), r_d * sinf(phi), sqrtf(fmax_f(0.0f, 1.0f - e1)));
                                    w_out = normalize3(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);
                                }
                                float cos_o = dot3(w_out, n_world);
                                if (cos_o <= 1e-7f) {
                                    terminated = true;
                                } else {
                                    float pdf_bsdf = cos_o * INV_PI_F;
                                    float pdf_imp  = eval_importance_pdf(hit_pt, w_out, imp_spheres, params.n_imp_spheres);
                                    float pdf = w_imp * pdf_imp + (1.0f - w_imp) * pdf_bsdf;
                                    mis_w = pdf_bsdf / fmax_f(1e-12f, pdf);
                                }
                            } else {
                                float e1 = (depth == 0u) ? qmc_b0.x : rand_uniform(rng);
                                float e2 = (depth == 0u) ? qmc_b0.y : rand_uniform(rng);
                                float r_d = sqrtf(e1), phi = 2.0f * PI_F * e2;
                                float3 o_loc = make_f3(r_d * cosf(phi), r_d * sinf(phi), sqrtf(fmax_f(0.0f, 1.0f - e1)));
                                w_out = normalize3(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);
                            }
                            if (!terminated) {
                                if (hero_collapsed) {
                                    throughput.x *= m0.x * mis_w;
                                } else {
                                    uint32_t b1 = b0 + params.bin_offsets.y; if (b1 >= n_bins) b1 -= n_bins;
                                    uint32_t b2 = b0 + params.bin_offsets.z; if (b2 >= n_bins) b2 -= n_bins;
                                    uint32_t b3 = b0 + params.bin_offsets.w; if (b3 >= n_bins) b3 -= n_bins;
                                    float4 alb = make_f4(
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
                            float ci = dot3(wo, n_world);
                            if (ci <= 1e-6f) {
                                terminated = true;
                            } else {
                                float f0 = fresnel_conductor(ci, m0.x, m0.y);
                                if (hero_collapsed) {
                                    throughput.x *= f0;
                                } else {
                                    uint32_t b1 = b0 + params.bin_offsets.y; if (b1 >= n_bins) b1 -= n_bins;
                                    uint32_t b2 = b0 + params.bin_offsets.z; if (b2 >= n_bins) b2 -= n_bins;
                                    uint32_t b3 = b0 + params.bin_offsets.w; if (b3 >= n_bins) b3 -= n_bins;
                                    float4 m1 = mat_spec_params[mbase + b1];
                                    float4 m2 = mat_spec_params[mbase + b2];
                                    float4 m3 = mat_spec_params[mbase + b3];
                                    throughput *= make_f4(
                                        f0,
                                        fresnel_conductor(ci, m1.x, m1.y),
                                        fresnel_conductor(ci, m2.x, m2.y),
                                        fresnel_conductor(ci, m3.x, m3.y)
                                    );
                                }
                                ray_dir = normalize3(2.0f * ci * n_world - wo);
                            }

                        } else if (mtype == MAT_ROUGH_CONDUCTOR) {
                            float3 T, B;
                            build_orthonormal_basis(n_world, T, B);
                            float3 i_loc = make_f3(dot3(wo, T), dot3(wo, B), dot3(wo, n_world));
                            if (i_loc.z <= 1e-6f) {
                                terminated = true;
                            } else {
                                float rough = m0.z;
                                float r2 = rough * rough;
                                float geom_w = 0.0f;
                                float ci_f = 0.0f;
                                float3 w_out = make_f3(0.0f);
                                if (use_imp) {
                                    float3 o_loc;
                                    if (rand_uniform(rng) < w_imp) {
                                        w_out = sample_importance_direction(hit_pt, imp_spheres, params.n_imp_spheres, rng);
                                        o_loc = make_f3(dot3(w_out, T), dot3(w_out, B), dot3(w_out, n_world));
                                    } else {
                                        float e1 = rand_uniform(rng), e2 = rand_uniform(rng);
                                        float theta = atanf(rough * sqrtf(e1 / fmax_f(1e-7f, 1.0f - e1)));
                                        float phi = 2.0f * PI_F * e2;
                                        float sin_t = sinf(theta);
                                        float3 h_loc = make_f3(cosf(phi) * sin_t, sinf(phi) * sin_t, cosf(theta));
                                        o_loc = 2.0f * dot3(i_loc, h_loc) * h_loc - i_loc;
                                        w_out = normalize3(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);
                                    }
                                    if (o_loc.z <= 1e-6f) {
                                        terminated = true;
                                    } else {
                                        float3 h_sum = i_loc + o_loc;
                                        float hlen = length3(h_sum);
                                        float3 h_loc = (hlen > 1e-7f) ? (h_sum / hlen) : make_f3(0.0f);
                                        if (hlen <= 1e-7f || h_loc.z <= 1e-6f) {
                                            terminated = true;
                                        } else {
                                            ci_f = fabsf(dot3(o_loc, h_loc));
                                            float D = ggx_d(h_loc.z, r2);
                                            float G = smith_g1_ggx(i_loc.z, r2) * smith_g1_ggx(o_loc.z, r2);
                                            float pdf_bsdf = (D * h_loc.z) / fmax_f(1e-12f, 4.0f * ci_f);
                                            float pdf_imp  = eval_importance_pdf(hit_pt, w_out, imp_spheres, params.n_imp_spheres);
                                            float pdf = w_imp * pdf_imp + (1.0f - w_imp) * pdf_bsdf;
                                            geom_w = ((G * D) / fmax_f(1e-12f, 4.0f * i_loc.z)) / fmax_f(1e-12f, pdf);
                                        }
                                    }
                                } else {
                                    float e1 = rand_uniform(rng), e2 = rand_uniform(rng);
                                    float theta = atanf(rough * sqrtf(e1 / fmax_f(1e-7f, 1.0f - e1)));
                                    float phi = 2.0f * PI_F * e2;
                                    float sin_t = sinf(theta);
                                    float3 h_loc = make_f3(cosf(phi) * sin_t, sinf(phi) * sin_t, cosf(theta));
                                    float idoth = dot3(i_loc, h_loc);
                                    float3 o_loc = 2.0f * idoth * h_loc - i_loc;
                                    if (o_loc.z <= 1e-6f) {
                                        terminated = true;
                                    } else {
                                        float G = smith_g1_ggx(i_loc.z, r2) * smith_g1_ggx(o_loc.z, r2);
                                        ci_f = fabsf(dot3(o_loc, h_loc));
                                        geom_w = (G * ci_f) / fmax_f(1e-7f, i_loc.z * h_loc.z);
                                        w_out = normalize3(o_loc.x * T + o_loc.y * B + o_loc.z * n_world);
                                    }
                                }
                                if (!terminated) {
                                    float f0 = fresnel_conductor(ci_f, m0.x, m0.y);
                                    if (hero_collapsed) {
                                        throughput.x *= geom_w * f0;
                                    } else {
                                        uint32_t b1 = b0 + params.bin_offsets.y; if (b1 >= n_bins) b1 -= n_bins;
                                        uint32_t b2 = b0 + params.bin_offsets.z; if (b2 >= n_bins) b2 -= n_bins;
                                        uint32_t b3 = b0 + params.bin_offsets.w; if (b3 >= n_bins) b3 -= n_bins;
                                        float4 m1 = mat_spec_params[mbase + b1];
                                        float4 m2 = mat_spec_params[mbase + b2];
                                        float4 m3 = mat_spec_params[mbase + b3];
                                        throughput *= geom_w * make_f4(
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
                        : fmax_f(fmax_f(throughput.x, throughput.y), fmax_f(throughput.z, throughput.w));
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
    out_var_xyz[tid]  = (params.cur_spp > 1u) ? (m2_acc / float(params.cur_spp - 1u)) : make_f3(0.0f);
    out_rays[tid]     = ray_counter;
}

} // namespace cherab_cuda
