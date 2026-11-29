#pragma once

#include "cuda_math.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <vector>

namespace cherab_cuda {

// Compact 32-byte BVH node (2 nodes per 64-byte cache line)
struct alignas(16) BVHNode {
    float    bmin_x, bmin_y, bmin_z;
    uint32_t left_or_first;  // internal: global index of left child (right = left + 1); leaf: global offset in prim/inst index array
    float    bmax_x, bmax_y, bmax_z;
    uint32_t count;          // 0 = internal node; >0 = leaf primitive/instance count
};
static_assert(sizeof(BVHNode) == 32, "BVHNode must be 32 bytes");

struct alignas(16) TLASInstance {
    float4   w2l_row0;
    float4   w2l_row1;
    float4   w2l_row2;
    uint32_t blas_root;
    uint32_t mesh_id;
    uint32_t inst_id;
    uint32_t pad;
};
static_assert(sizeof(TLASInstance) == 64, "TLASInstance must be 64 bytes");

struct BVHAccelView {
    const BVHNode      *tlas_nodes;
    const uint32_t     *tlas_inst_indices;
    const TLASInstance *tlas_instances;
    const BVHNode      *blas_nodes;
    const uint32_t     *blas_prim_indices;
    const MeshInfo     *meshes;
    const float3       *verts_3d;
    const uint3        *tris_3d;
    uint32_t            has_tlas;
};

struct RayHit {
    float    distance;
    uint32_t instance_id;
    uint32_t primitive_id;
    float2   bc;
    bool     hit;
};

// ============================================================================
// Device + Host Ray-AABB and Ray-Triangle Intersection
// ============================================================================
CUDA_HD CUDA_FORCEINLINE float safe_rcp(float d) {
    if (fabsf(d) > 1e-20f) return 1.0f / d;
    return (d >= 0.0f) ? 1e20f : -1e20f;
}

CUDA_HD CUDA_FORCEINLINE float intersect_aabb(
    float3 orig, float3 inv_dir, float t_min, float t_max, const BVHNode &n
) {
    float tx0 = (n.bmin_x - orig.x) * inv_dir.x;
    float tx1 = (n.bmax_x - orig.x) * inv_dir.x;
    float tmin = fmin_f(tx0, tx1);
    float tmax = fmax_f(tx0, tx1);

    float ty0 = (n.bmin_y - orig.y) * inv_dir.y;
    float ty1 = (n.bmax_y - orig.y) * inv_dir.y;
    tmin = fmax_f(tmin, fmin_f(ty0, ty1));
    tmax = fmin_f(tmax, fmax_f(ty0, ty1));

    float tz0 = (n.bmin_z - orig.z) * inv_dir.z;
    float tz1 = (n.bmax_z - orig.z) * inv_dir.z;
    tmin = fmax_f(tmin, fmin_f(tz0, tz1));
    tmax = fmin_f(tmax, fmax_f(tz0, tz1));

    if (tmax >= fmax_f(tmin, t_min) && tmin <= t_max) {
        return fmax_f(tmin, t_min);
    }
    return 1e30f;
}

CUDA_HD CUDA_FORCEINLINE bool intersect_triangle_mt(
    float3 orig, float3 dir, float t_min, float t_best,
    float3 v0, float3 v1, float3 v2,
    float &out_t, float2 &out_bc
) {
    float3 e1 = v1 - v0;
    float3 e2 = v2 - v0;
    float3 h = cross3(dir, e2);
    float a = dot3(e1, h);
    if (fabsf(a) < 1e-12f) return false;

    float f = 1.0f / a;
    float3 s = orig - v0;
    float u = f * dot3(s, h);
    if (u < -1e-6f || u > 1.0f + 1e-6f) return false;

    float3 q = cross3(s, e1);
    float v = f * dot3(dir, q);
    if (v < -1e-6f || u + v > 1.0f + 1e-6f) return false;

    float t = f * dot3(e2, q);
    if (t <= t_min || t >= t_best) return false;

    u = clamp_f(u, 0.0f, 1.0f);
    v = clamp_f(v, 0.0f, 1.0f - u);
    out_t = t;
    out_bc = make_f2(u, v);
    return true;
}

// Traverse a single mesh BLAS in instance-local space (unnormalized loc_d keeps t == world distance)
CUDA_HD inline void intersect_blas(
    const BVHAccelView &accel,
    uint32_t blas_root,
    uint32_t mesh_id,
    uint32_t inst_id,
    float3 loc_o,
    float3 loc_d,
    float t_min,
    RayHit &hit
) {
    float3 inv_d = make_f3(safe_rcp(loc_d.x), safe_rcp(loc_d.y), safe_rcp(loc_d.z));
    MeshInfo mi = accel.meshes[mesh_id];

    float root_t = intersect_aabb(loc_o, inv_d, t_min, hit.distance, accel.blas_nodes[blas_root]);
    if (root_t >= hit.distance) return;

    uint32_t stack_idx[64];
    float    stack_t[64];
    int sp = 0;
    uint32_t cur = blas_root;

    while (true) {
        const BVHNode &node = accel.blas_nodes[cur];
        if (node.count > 0u) {
            uint32_t first = node.left_or_first;
            uint32_t end = first + node.count;
            for (uint32_t i = first; i < end; ++i) {
                uint32_t prim_id = accel.blas_prim_indices[i];
                uint3 tri = accel.tris_3d[mi.tri_offset + prim_id];
                float3 v0 = accel.verts_3d[mi.vertex_offset + tri.x];
                float3 v1 = accel.verts_3d[mi.vertex_offset + tri.y];
                float3 v2 = accel.verts_3d[mi.vertex_offset + tri.z];
                float t_cand;
                float2 bc_cand;
                if (intersect_triangle_mt(loc_o, loc_d, t_min, hit.distance, v0, v1, v2, t_cand, bc_cand)) {
                    hit.distance = t_cand;
                    hit.instance_id = inst_id;
                    hit.primitive_id = prim_id;
                    hit.bc = bc_cand;
                    hit.hit = true;
                }
            }
        } else {
            uint32_t c0 = node.left_or_first;
            uint32_t c1 = c0 + 1u;
            float t0 = intersect_aabb(loc_o, inv_d, t_min, hit.distance, accel.blas_nodes[c0]);
            float t1 = intersect_aabb(loc_o, inv_d, t_min, hit.distance, accel.blas_nodes[c1]);
            bool hit0 = (t0 < hit.distance);
            bool hit1 = (t1 < hit.distance);
            if (hit0 && hit1) {
                if (t0 <= t1) {
                    if (sp < 64) { stack_idx[sp] = c1; stack_t[sp] = t1; ++sp; }
                    cur = c0;
                    continue;
                } else {
                    if (sp < 64) { stack_idx[sp] = c0; stack_t[sp] = t0; ++sp; }
                    cur = c1;
                    continue;
                }
            } else if (hit0) {
                cur = c0;
                continue;
            } else if (hit1) {
                cur = c1;
                continue;
            }
        }

        // Pop next valid node
        bool popped = false;
        while (sp > 0) {
            --sp;
            if (stack_t[sp] < hit.distance) {
                cur = stack_idx[sp];
                popped = true;
                break;
            }
        }
        if (!popped) break;
    }
}

// Traverse 2-level TLAS -> BLAS in world space
CUDA_HD inline RayHit intersect_tlas(
    const BVHAccelView &accel,
    float3 ray_o,
    float3 ray_d,
    float t_min,
    float t_max
) {
    RayHit hit;
    hit.distance = t_max;
    hit.instance_id = 0u;
    hit.primitive_id = 0u;
    hit.bc = make_f2(0.0f, 0.0f);
    hit.hit = false;

    if (!accel.has_tlas) return hit;

    float3 inv_d = make_f3(safe_rcp(ray_d.x), safe_rcp(ray_d.y), safe_rcp(ray_d.z));
    float root_t = intersect_aabb(ray_o, inv_d, t_min, hit.distance, accel.tlas_nodes[0]);
    if (root_t >= hit.distance) return hit;

    uint32_t stack_idx[64];
    float    stack_t[64];
    int sp = 0;
    uint32_t cur = 0u;

    while (true) {
        const BVHNode &node = accel.tlas_nodes[cur];
        if (node.count > 0u) {
            uint32_t first = node.left_or_first;
            uint32_t end = first + node.count;
            for (uint32_t i = first; i < end; ++i) {
                uint32_t ti_idx = accel.tlas_inst_indices[i];
                const TLASInstance &inst = accel.tlas_instances[ti_idx];
                float3 loc_o = make_f3(
                    dot3(f4_xyz(inst.w2l_row0), ray_o) + inst.w2l_row0.w,
                    dot3(f4_xyz(inst.w2l_row1), ray_o) + inst.w2l_row1.w,
                    dot3(f4_xyz(inst.w2l_row2), ray_o) + inst.w2l_row2.w
                );
                float3 loc_d = make_f3(
                    dot3(f4_xyz(inst.w2l_row0), ray_d),
                    dot3(f4_xyz(inst.w2l_row1), ray_d),
                    dot3(f4_xyz(inst.w2l_row2), ray_d)
                );
                intersect_blas(accel, inst.blas_root, inst.mesh_id, inst.inst_id, loc_o, loc_d, t_min, hit);
            }
        } else {
            uint32_t c0 = node.left_or_first;
            uint32_t c1 = c0 + 1u;
            float t0 = intersect_aabb(ray_o, inv_d, t_min, hit.distance, accel.tlas_nodes[c0]);
            float t1 = intersect_aabb(ray_o, inv_d, t_min, hit.distance, accel.tlas_nodes[c1]);
            bool hit0 = (t0 < hit.distance);
            bool hit1 = (t1 < hit.distance);
            if (hit0 && hit1) {
                if (t0 <= t1) {
                    if (sp < 64) { stack_idx[sp] = c1; stack_t[sp] = t1; ++sp; }
                    cur = c0;
                    continue;
                } else {
                    if (sp < 64) { stack_idx[sp] = c0; stack_t[sp] = t0; ++sp; }
                    cur = c1;
                    continue;
                }
            } else if (hit0) {
                cur = c0;
                continue;
            } else if (hit1) {
                cur = c1;
                continue;
            }
        }

        bool popped = false;
        while (sp > 0) {
            --sp;
            if (stack_t[sp] < hit.distance) {
                cur = stack_idx[sp];
                popped = true;
                break;
            }
        }
        if (!popped) break;
    }

    return hit;
}

// ============================================================================
// Host-Side SAH Binned 2-Level BVH Builder (C++17, zero external deps)
// ============================================================================
struct HostAABB {
    float bmin[3];
    float bmax[3];

    static HostAABB empty() {
        HostAABB b;
        b.bmin[0] = b.bmin[1] = b.bmin[2] = FLT_MAX;
        b.bmax[0] = b.bmax[1] = b.bmax[2] = -FLT_MAX;
        return b;
    }
    void grow(float x, float y, float z) {
        if (x < bmin[0]) bmin[0] = x;
        if (y < bmin[1]) bmin[1] = y;
        if (z < bmin[2]) bmin[2] = z;
        if (x > bmax[0]) bmax[0] = x;
        if (y > bmax[1]) bmax[1] = y;
        if (z > bmax[2]) bmax[2] = z;
    }
    void grow(const HostAABB &o) {
        for (int a = 0; a < 3; ++a) {
            if (o.bmin[a] < bmin[a]) bmin[a] = o.bmin[a];
            if (o.bmax[a] > bmax[a]) bmax[a] = o.bmax[a];
        }
    }
    void pad(float eps) {
        for (int a = 0; a < 3; ++a) {
            bmin[a] -= eps;
            bmax[a] += eps;
        }
    }
    float area() const {
        float ex = bmax[0] - bmin[0];
        float ey = bmax[1] - bmin[1];
        float ez = bmax[2] - bmin[2];
        if (ex < 0.0f || ey < 0.0f || ez < 0.0f) return 0.0f;
        return 2.0f * (ex * ey + ey * ez + ez * ex);
    }
};

struct HostPrimInfo {
    HostAABB bounds;
    float    centroid[3];
    uint32_t orig_id;
};

struct HostBVHBuildResult {
    std::vector<BVHNode>      blas_nodes;
    std::vector<uint32_t>     blas_prim_indices;
    std::vector<uint32_t>     mesh_blas_roots;
    std::vector<HostAABB>     mesh_local_bounds;
    std::vector<uint8_t>      mesh_has_tris;

    std::vector<BVHNode>      tlas_nodes;
    std::vector<uint32_t>     tlas_inst_indices;
    std::vector<TLASInstance> tlas_instances;
    uint32_t                  has_tlas = 0u;
};

namespace detail {

inline void build_sah_recursive(
    std::vector<BVHNode> &nodes,
    std::vector<uint32_t> &indices,
    std::vector<HostPrimInfo> &prims,
    uint32_t node_idx,
    uint32_t first,
    uint32_t count,
    uint32_t index_base,
    int depth,
    uint32_t max_leaf_size
) {
    HostAABB bounds = HostAABB::empty();
    HostAABB cbounds = HostAABB::empty();
    for (uint32_t i = 0; i < count; ++i) {
        const HostPrimInfo &p = prims[first + i];
        bounds.grow(p.bounds);
        cbounds.grow(p.centroid[0], p.centroid[1], p.centroid[2]);
    }
    bounds.pad(1e-5f);

    BVHNode &n_init = nodes[node_idx];
    n_init.bmin_x = bounds.bmin[0];
    n_init.bmin_y = bounds.bmin[1];
    n_init.bmin_z = bounds.bmin[2];
    n_init.bmax_x = bounds.bmax[0];
    n_init.bmax_y = bounds.bmax[1];
    n_init.bmax_z = bounds.bmax[2];

    if (count <= max_leaf_size || depth >= 56) {
        n_init.left_or_first = index_base + first;
        n_init.count = count;
        for (uint32_t i = 0; i < count; ++i) {
            indices[index_base + first + i] = prims[first + i].orig_id;
        }
        return;
    }

    constexpr int kBins = 12;
    struct Bin {
        HostAABB bounds;
        uint32_t count;
    };

    float parent_area = bounds.area();
    float best_cost = FLT_MAX;
    int   best_axis = -1;
    int   best_split = -1;

    if (parent_area > 0.0f) {
        for (int axis = 0; axis < 3; ++axis) {
            float cmin = cbounds.bmin[axis];
            float cmax = cbounds.bmax[axis];
            float extent = cmax - cmin;
            if (extent <= 1e-7f) continue;

            Bin bins[kBins];
            for (int b = 0; b < kBins; ++b) {
                bins[b].bounds = HostAABB::empty();
                bins[b].count = 0u;
            }
            float scale = float(kBins) / extent;
            for (uint32_t i = 0; i < count; ++i) {
                int bi = int((prims[first + i].centroid[axis] - cmin) * scale);
                if (bi < 0) bi = 0;
                if (bi >= kBins) bi = kBins - 1;
                bins[bi].count += 1u;
                bins[bi].bounds.grow(prims[first + i].bounds);
            }

            float left_area[kBins - 1];
            uint32_t left_count[kBins - 1];
            HostAABB lb = HostAABB::empty();
            uint32_t lc = 0u;
            for (int b = 0; b < kBins - 1; ++b) {
                lc += bins[b].count;
                if (bins[b].count > 0u) lb.grow(bins[b].bounds);
                left_count[b] = lc;
                left_area[b] = (lc > 0u) ? lb.area() : 0.0f;
            }

            HostAABB rb = HostAABB::empty();
            uint32_t rc = 0u;
            for (int b = kBins - 1; b >= 1; --b) {
                rc += bins[b].count;
                if (bins[b].count > 0u) rb.grow(bins[b].bounds);
                uint32_t l_cnt = left_count[b - 1];
                if (l_cnt == 0u || rc == 0u) continue;
                float cost = 1.0f + (float(l_cnt) * left_area[b - 1] + float(rc) * rb.area()) / parent_area;
                if (cost < best_cost) {
                    best_cost = cost;
                    best_axis = axis;
                    best_split = b;
                }
            }
        }
    }

    uint32_t mid = first;
    if (best_axis >= 0 && best_cost < float(count)) {
        float cmin = cbounds.bmin[best_axis];
        float extent = cbounds.bmax[best_axis] - cmin;
        float scale = float(kBins) / extent;
        auto it = std::partition(
            prims.begin() + first,
            prims.begin() + first + count,
            [&](const HostPrimInfo &p) {
                int bi = int((p.centroid[best_axis] - cmin) * scale);
                if (bi < 0) bi = 0;
                if (bi >= kBins) bi = kBins - 1;
                return bi < best_split;
            }
        );
        mid = static_cast<uint32_t>(it - prims.begin());
    }

    // Fallback to equal-counts split if SAH didn't partition (or degenerate centroids)
    if (mid == first || mid == first + count) {
        if (count <= max_leaf_size * 2u) {
            nodes[node_idx].left_or_first = index_base + first;
            nodes[node_idx].count = count;
            for (uint32_t i = 0; i < count; ++i) {
                indices[index_base + first + i] = prims[first + i].orig_id;
            }
            return;
        }
        int axis = 0;
        float ex = cbounds.bmax[0] - cbounds.bmin[0];
        float ey = cbounds.bmax[1] - cbounds.bmin[1];
        float ez = cbounds.bmax[2] - cbounds.bmin[2];
        if (ey > ex && ey >= ez) axis = 1;
        else if (ez > ex && ez >= ey) axis = 2;
        mid = first + count / 2u;
        std::nth_element(
            prims.begin() + first,
            prims.begin() + mid,
            prims.begin() + first + count,
            [axis](const HostPrimInfo &a, const HostPrimInfo &b) {
                return a.centroid[axis] < b.centroid[axis];
            }
        );
    }

    uint32_t left_idx = static_cast<uint32_t>(nodes.size());
    nodes.resize(left_idx + 2u);
    nodes[node_idx].left_or_first = left_idx;
    nodes[node_idx].count = 0u;

    uint32_t left_cnt = mid - first;
    uint32_t right_cnt = count - left_cnt;

    build_sah_recursive(nodes, indices, prims, left_idx,      first, left_cnt,  index_base, depth + 1, max_leaf_size);
    build_sah_recursive(nodes, indices, prims, left_idx + 1u, mid,   right_cnt, index_base, depth + 1, max_leaf_size);
}

inline bool invert_affine_3x4(const float m[12], float4 &r0, float4 &r1, float4 &r2) {
    double a00 = m[0], a01 = m[1], a02 = m[2],  tx = m[3];
    double a10 = m[4], a11 = m[5], a12 = m[6],  ty = m[7];
    double a20 = m[8], a21 = m[9], a22 = m[10], tz = m[11];

    double c00 =  (a11 * a22 - a12 * a21);
    double c01 = -(a10 * a22 - a12 * a20);
    double c02 =  (a10 * a21 - a11 * a20);

    double det = a00 * c00 + a01 * c01 + a02 * c02;
    if (std::fabs(det) < 1e-18) return false;
    double inv_det = 1.0 / det;

    double i00 = c00 * inv_det;
    double i01 = -(a01 * a22 - a02 * a21) * inv_det;
    double i02 =  (a01 * a12 - a02 * a11) * inv_det;

    double i10 = c01 * inv_det;
    double i11 =  (a00 * a22 - a02 * a20) * inv_det;
    double i12 = -(a00 * a12 - a02 * a10) * inv_det;

    double i20 = c02 * inv_det;
    double i21 = -(a00 * a21 - a01 * a20) * inv_det;
    double i22 =  (a00 * a11 - a01 * a10) * inv_det;

    double itx = -(i00 * tx + i01 * ty + i02 * tz);
    double ity = -(i10 * tx + i11 * ty + i12 * tz);
    double itz = -(i20 * tx + i21 * ty + i22 * tz);

    r0 = make_f4((float)i00, (float)i01, (float)i02, (float)itx);
    r1 = make_f4((float)i10, (float)i11, (float)i12, (float)ity);
    r2 = make_f4((float)i20, (float)i21, (float)i22, (float)itz);
    return true;
}

} // namespace detail

inline HostBVHBuildResult build_scene_bvh(
    const std::vector<MeshInfo> &mesh_infos,
    const std::vector<uint32_t> &mesh_tri_counts,
    const std::vector<float>    &all_verts_3d,
    const std::vector<uint32_t> &all_tris_3d,
    const float                 *inst_transforms,  // [n_inst * 12] row-major 3x4 local->world
    const uint32_t              *inst_mesh_ids,    // [n_inst]
    uint32_t                     n_inst
) {
    HostBVHBuildResult res;
    size_t n_meshes = mesh_infos.size();
    res.mesh_blas_roots.resize(n_meshes, 0u);
    res.mesh_local_bounds.resize(n_meshes, HostAABB::empty());
    res.mesh_has_tris.resize(n_meshes, 0u);

    size_t total_tris = 0;
    for (uint32_t nt : mesh_tri_counts) total_tris += nt;
    res.blas_nodes.reserve(total_tris * 2u + n_meshes + 1u);
    res.blas_prim_indices.resize(total_tris);

    uint32_t prim_cursor = 0u;
    for (size_t m = 0; m < n_meshes; ++m) {
        uint32_t nt = mesh_tri_counts[m];
        if (nt == 0u) {
            res.mesh_has_tris[m] = 0u;
            continue;
        }
        res.mesh_has_tris[m] = 1u;
        const MeshInfo &mi = mesh_infos[m];

        std::vector<HostPrimInfo> prims(nt);
        for (uint32_t t = 0; t < nt; ++t) {
            uint32_t t_base = (mi.tri_offset + t) * 3u;
            uint32_t i0 = mi.vertex_offset + all_tris_3d[t_base + 0u];
            uint32_t i1 = mi.vertex_offset + all_tris_3d[t_base + 1u];
            uint32_t i2 = mi.vertex_offset + all_tris_3d[t_base + 2u];
            const float *v0 = &all_verts_3d[(size_t)i0 * 3u];
            const float *v1 = &all_verts_3d[(size_t)i1 * 3u];
            const float *v2 = &all_verts_3d[(size_t)i2 * 3u];

            HostAABB b = HostAABB::empty();
            b.grow(v0[0], v0[1], v0[2]);
            b.grow(v1[0], v1[1], v1[2]);
            b.grow(v2[0], v2[1], v2[2]);

            prims[t].bounds = b;
            prims[t].centroid[0] = (v0[0] + v1[0] + v2[0]) * (1.0f / 3.0f);
            prims[t].centroid[1] = (v0[1] + v1[1] + v2[1]) * (1.0f / 3.0f);
            prims[t].centroid[2] = (v0[2] + v1[2] + v2[2]) * (1.0f / 3.0f);
            prims[t].orig_id = t;
        }

        uint32_t root_idx = static_cast<uint32_t>(res.blas_nodes.size());
        res.blas_nodes.emplace_back();
        res.mesh_blas_roots[m] = root_idx;

        detail::build_sah_recursive(
            res.blas_nodes, res.blas_prim_indices, prims,
            root_idx, 0u, nt, prim_cursor, 0, 4u
        );
        prim_cursor += nt;

        const BVHNode &rn = res.blas_nodes[root_idx];
        HostAABB mb;
        mb.bmin[0] = rn.bmin_x; mb.bmin[1] = rn.bmin_y; mb.bmin[2] = rn.bmin_z;
        mb.bmax[0] = rn.bmax_x; mb.bmax[1] = rn.bmax_y; mb.bmax[2] = rn.bmax_z;
        res.mesh_local_bounds[m] = mb;
    }

    // Build TLAS instances & world AABBs
    std::vector<HostPrimInfo> tlas_prims;
    tlas_prims.reserve(n_inst);
    res.tlas_instances.reserve(n_inst);

    for (uint32_t i = 0; i < n_inst; ++i) {
        uint32_t mid = inst_mesh_ids[i];
        if (mid >= n_meshes || !res.mesh_has_tris[mid]) continue;

        const float *m = inst_transforms + (size_t)i * 12u;
        TLASInstance ti;
        if (!detail::invert_affine_3x4(m, ti.w2l_row0, ti.w2l_row1, ti.w2l_row2)) {
            continue;
        }
        ti.blas_root = res.mesh_blas_roots[mid];
        ti.mesh_id   = mid;
        ti.inst_id   = i;
        ti.pad       = 0u;

        uint32_t ti_idx = static_cast<uint32_t>(res.tlas_instances.size());
        res.tlas_instances.push_back(ti);

        const HostAABB &lb = res.mesh_local_bounds[mid];
        HostAABB wb = HostAABB::empty();
        for (int cx = 0; cx < 2; ++cx) {
            float lx = cx ? lb.bmax[0] : lb.bmin[0];
            for (int cy = 0; cy < 2; ++cy) {
                float ly = cy ? lb.bmax[1] : lb.bmin[1];
                for (int cz = 0; cz < 2; ++cz) {
                    float lz = cz ? lb.bmax[2] : lb.bmin[2];
                    float wx = m[0] * lx + m[1] * ly + m[2]  * lz + m[3];
                    float wy = m[4] * lx + m[5] * ly + m[6]  * lz + m[7];
                    float wz = m[8] * lx + m[9] * ly + m[10] * lz + m[11];
                    wb.grow(wx, wy, wz);
                }
            }
        }
        wb.pad(1e-5f);

        HostPrimInfo pi;
        pi.bounds = wb;
        pi.centroid[0] = 0.5f * (wb.bmin[0] + wb.bmax[0]);
        pi.centroid[1] = 0.5f * (wb.bmin[1] + wb.bmax[1]);
        pi.centroid[2] = 0.5f * (wb.bmin[2] + wb.bmax[2]);
        pi.orig_id = ti_idx;
        tlas_prims.push_back(pi);
    }

    if (!tlas_prims.empty()) {
        res.has_tlas = 1u;
        uint32_t n_valid = static_cast<uint32_t>(tlas_prims.size());
        res.tlas_nodes.reserve(n_valid * 2u + 1u);
        res.tlas_nodes.emplace_back();
        res.tlas_inst_indices.resize(n_valid);

        detail::build_sah_recursive(
            res.tlas_nodes, res.tlas_inst_indices, tlas_prims,
            0u, 0u, n_valid, 0u, 0, 2u
        );
    }

    return res;
}

} // namespace cherab_cuda
