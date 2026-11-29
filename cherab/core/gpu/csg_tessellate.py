"""
Exact & smooth-normal triangle mesh tessellation for Raysect analytic and CSG
primitives (`Box`, `Sphere`, `Cylinder`, `Subtract`, `Intersect`, `Union`).

Produces strictly outward-oriented, watertight triangle meshes in each
primitive's local coordinate frame so Apple Metal hardware ray tracing
matches Raysect's analytic primitives (including refractive `Dielectric`
entering/exiting orientation and smooth curved normals).
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from raysect.core import Point3D
from raysect.primitive import Box, Cylinder, Intersect, Sphere, Subtract, Union


def _affine_to_4x4(m) -> np.ndarray:
    arr = np.eye(4, dtype=np.float64)
    for r in range(4):
        for c in range(4):
            arr[r, c] = float(m[r, c])
    return arr


def _transform_mesh(
    verts: np.ndarray,
    tris: np.ndarray,
    vnorms: Optional[np.ndarray],
    vnorm_tris: Optional[np.ndarray],
    mat4: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Transform mesh vertices and normals by a 4x4 affine matrix."""
    lin = mat4[:3, :3]
    trans = mat4[:3, 3]
    v_out = verts @ lin.T + trans[None, :]
    t_out = tris.copy()
    vn_out = None
    vnt_out = None

    det = float(np.linalg.det(lin))
    if det < 0.0:
        # Reflection flips handedness; swap winding to preserve outward orientation
        t_out = t_out[:, [0, 2, 1]]

    if vnorms is not None and vnorm_tris is not None:
        nmat = np.linalg.inv(lin).T
        vn_out = vnorms @ nmat.T
        nlen = np.linalg.norm(vn_out, axis=1, keepdims=True)
        vn_out = np.where(nlen > 1e-15, vn_out / np.maximum(nlen, 1e-15), np.array([0.0, 0.0, 1.0]))
        vnt_out = vnorm_tris.copy()
        if det < 0.0:
            vnt_out = vnt_out[:, [0, 2, 1]]

    return v_out, t_out, vn_out, vnt_out


def tessellate_box(
    prim: Box,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Exact 12-triangle outward-oriented mesh for a Raysect Box."""
    lo = prim.lower
    hi = prim.upper
    x0, y0, z0 = float(lo.x), float(lo.y), float(lo.z)
    x1, y1, z1 = float(hi.x), float(hi.y), float(hi.z)

    verts = np.array(
        [
            [x0, y0, z0],  # 0
            [x1, y0, z0],  # 1
            [x1, y1, z0],  # 2
            [x0, y1, z0],  # 3
            [x0, y0, z1],  # 4
            [x1, y0, z1],  # 5
            [x1, y1, z1],  # 6
            [x0, y1, z1],  # 7
        ],
        dtype=np.float64,
    )
    # Strictly outward CCW triangles
    tris = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # -Z
            [4, 5, 6], [4, 6, 7],  # +Z
            [0, 1, 5], [0, 5, 4],  # -Y
            [3, 6, 2], [3, 7, 6],  # +Y
            [0, 4, 7], [0, 7, 3],  # -X
            [1, 2, 6], [1, 6, 5],  # +X
        ],
        dtype=np.uint32,
    )
    vnorms = np.array(
        [
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    vnorm_tris = np.array(
        [
            [0, 0, 0], [0, 0, 0],
            [1, 1, 1], [1, 1, 1],
            [2, 2, 2], [2, 2, 2],
            [3, 3, 3], [3, 3, 3],
            [4, 4, 4], [4, 4, 4],
            [5, 5, 5], [5, 5, 5],
        ],
        dtype=np.uint32,
    )
    return verts, tris, vnorms, vnorm_tris, 0


def tessellate_sphere(
    prim: Sphere, subdivisions: int = 3
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Smooth-normal subdivided icosphere (default 1,280 tris) for a Raysect Sphere."""
    r = float(prim.radius)
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    v_list = [
        [-1.0, phi, 0.0], [1.0, phi, 0.0], [-1.0, -phi, 0.0], [1.0, -phi, 0.0],
        [0.0, -1.0, phi], [0.0, 1.0, phi], [0.0, -1.0, -phi], [0.0, 1.0, -phi],
        [phi, 0.0, -1.0], [phi, 0.0, 1.0], [-phi, 0.0, -1.0], [-phi, 0.0, 1.0],
    ]
    verts = np.array(v_list, dtype=np.float64)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    tris = np.array(
        [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ],
        dtype=np.uint32,
    )

    for _ in range(subdivisions):
        v_list = verts.tolist()
        edge_mid = {}

        def get_mid(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            if key in edge_mid:
                return edge_mid[key]
            pa = verts[a]
            pb = verts[b]
            m = pa + pb
            m /= np.linalg.norm(m)
            idx = len(v_list)
            v_list.append(m.tolist())
            edge_mid[key] = idx
            return idx

        new_tris = []
        for a, b, c in tris:
            a, b, c = int(a), int(b), int(c)
            ab = get_mid(a, b)
            bc = get_mid(b, c)
            ca = get_mid(c, a)
            new_tris.append([a, ab, ca])
            new_tris.append([b, bc, ab])
            new_tris.append([c, ca, bc])
            new_tris.append([ab, bc, ca])
        verts = np.array(v_list, dtype=np.float64)
        tris = np.array(new_tris, dtype=np.uint32)

    vnorms = verts.copy()
    verts = verts * r
    return verts, tris, vnorms, tris.copy(), 1


def tessellate_cylinder(
    prim: Cylinder, segments: int = 256
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    High-resolution smooth-normal cylinder along +Z in [0, height].
    Uses 256 angular segments so concentric thin shells (e.g. 0.1 mm gap)
    never interpenetrate, with smooth radial side normals and flat cap normals.
    """
    r = float(prim.radius)
    h = float(prim.height)
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    ca = np.cos(angles)
    sa = np.sin(angles)

    # Vertices: 0..N-1 bottom ring, N..2N-1 top ring, 2N bottom center, 2N+1 top center
    verts = np.zeros((2 * segments + 2, 3), dtype=np.float64)
    verts[:segments, 0] = r * ca
    verts[:segments, 1] = r * sa
    verts[:segments, 2] = 0.0
    verts[segments : 2 * segments, 0] = r * ca
    verts[segments : 2 * segments, 1] = r * sa
    verts[segments : 2 * segments, 2] = h
    verts[2 * segments] = [0.0, 0.0, 0.0]
    verts[2 * segments + 1] = [0.0, 0.0, h]

    # Normals: 0..N-1 radial, N = (0,0,-1), N+1 = (0,0,+1)
    vnorms = np.zeros((segments + 2, 3), dtype=np.float64)
    vnorms[:segments, 0] = ca
    vnorms[:segments, 1] = sa
    vnorms[segments] = [0.0, 0.0, -1.0]
    vnorms[segments + 1] = [0.0, 0.0, 1.0]

    tris = []
    vntris = []
    n_bot = segments
    n_top = segments + 1
    c_bot = 2 * segments
    c_top = 2 * segments + 1

    for i in range(segments):
        j = (i + 1) % segments
        b0, b1 = i, j
        t0, t1 = segments + i, segments + j

        # Side wall (outward CCW)
        tris.append([b0, b1, t1])
        vntris.append([i, j, j])
        tris.append([b0, t1, t0])
        vntris.append([i, j, i])

        # Bottom cap (normal -Z)
        tris.append([c_bot, b1, b0])
        vntris.append([n_bot, n_bot, n_bot])

        # Top cap (normal +Z)
        tris.append([c_top, t0, t1])
        vntris.append([n_top, n_top, n_top])

    return (
        verts,
        np.array(tris, dtype=np.uint32),
        vnorms,
        np.array(vntris, dtype=np.uint32),
        1,
    )


def _split_polygon_by_plane(
    pts: np.ndarray,
    norms: np.ndarray,
    plane_n: np.ndarray,
    plane_d: float,
    eps: float = 1e-10,
) -> Tuple[Optional[Tuple[np.ndarray, np.ndarray]], Optional[Tuple[np.ndarray, np.ndarray]]]:
    """
    Split a convex polygon (pts, norms) by plane dot(plane_n, x) = plane_d.
    Returns (front_poly, back_poly), where each is (pts, norms) or None.
    """
    dists = pts @ plane_n - plane_d
    d_max = float(dists.max())
    d_min = float(dists.min())
    if d_min >= -eps:
        return (pts, norms), None
    if d_max <= eps:
        return None, (pts, norms)

    f_pts: List[np.ndarray] = []
    f_nrm: List[np.ndarray] = []
    b_pts: List[np.ndarray] = []
    b_nrm: List[np.ndarray] = []

    k = len(pts)
    for i in range(k):
        j = (i + 1) % k
        pi, pj = pts[i], pts[j]
        ni, nj = norms[i], norms[j]
        di, dj = float(dists[i]), float(dists[j])

        if di >= -eps:
            f_pts.append(pi)
            f_nrm.append(ni)
        if di <= eps:
            b_pts.append(pi)
            b_nrm.append(ni)

        # Strict crossing
        if (di > eps and dj < -eps) or (di < -eps and dj > eps):
            t = di / (di - dj)
            pm = pi + t * (pj - pi)
            nm = (1.0 - t) * ni + t * nj
            nl = float(np.linalg.norm(nm))
            nm = nm / nl if nl > 1e-15 else ni
            f_pts.append(pm)
            f_nrm.append(nm)
            b_pts.append(pm)
            b_nrm.append(nm)

    def _clean(pl, nl):
        if len(pl) < 3:
            return None
        out_p = [pl[0]]
        out_n = [nl[0]]
        for p, n in zip(pl[1:], nl[1:]):
            if float(np.linalg.norm(p - out_p[-1])) > 1e-12:
                out_p.append(p)
                out_n.append(n)
        if len(out_p) >= 2 and float(np.linalg.norm(out_p[-1] - out_p[0])) <= 1e-12:
            out_p.pop()
            out_n.pop()
        if len(out_p) < 3:
            return None
        return np.array(out_p, dtype=np.float64), np.array(out_n, dtype=np.float64)

    return _clean(f_pts, f_nrm), _clean(b_pts, b_nrm)


def _extract_unique_planes_with_aabbs(
    verts: np.ndarray, tris: np.ndarray, tol_n: float = 1e-6, tol_d: float = 1e-7
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Group coplanar triangles into unique cutting planes and return
    (plane_normals, plane_ds, plane_bb_min, plane_bb_max).
    """
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    flen = np.linalg.norm(fn, axis=1)
    valid = flen > 1e-15
    v0, v1, v2, fn, flen = v0[valid], v1[valid], v2[valid], fn[valid], flen[valid]
    fn = fn / flen[:, None]
    fd = np.einsum("ij,ij->i", fn, v0)

    # Canonicalize plane sign so opposite faces with same plane merge
    flip = (
        (fn[:, 0] < -tol_n)
        | ((np.abs(fn[:, 0]) <= tol_n) & (fn[:, 1] < -tol_n))
        | ((np.abs(fn[:, 0]) <= tol_n) & (np.abs(fn[:, 1]) <= tol_n) & (fn[:, 2] < 0.0))
    )
    fn[flip] = -fn[flip]
    fd[flip] = -fd[flip]

    tri_min = np.minimum(np.minimum(v0, v1), v2)
    tri_max = np.maximum(np.maximum(v0, v1), v2)

    # Fast hash quantization for deduplication
    keys = np.round(np.column_stack([fn * 1e5, fd * 1e6])).astype(np.int64)
    planes_n: List[np.ndarray] = []
    planes_d: List[float] = []
    planes_min: List[np.ndarray] = []
    planes_max: List[np.ndarray] = []
    key_map = {}

    for i in range(len(fn)):
        k = (int(keys[i, 0]), int(keys[i, 1]), int(keys[i, 2]), int(keys[i, 3]))
        idx = key_map.get(k)
        if idx is None:
            key_map[k] = len(planes_n)
            planes_n.append(fn[i])
            planes_d.append(float(fd[i]))
            planes_min.append(tri_min[i].copy())
            planes_max.append(tri_max[i].copy())
        else:
            planes_min[idx] = np.minimum(planes_min[idx], tri_min[i])
            planes_max[idx] = np.maximum(planes_max[idx], tri_max[i])

    if not planes_n:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
        )
    return (
        np.asarray(planes_n, dtype=np.float64),
        np.asarray(planes_d, dtype=np.float64),
        np.asarray(planes_min, dtype=np.float64),
        np.asarray(planes_max, dtype=np.float64),
    )


def _split_and_classify_mesh(
    verts: np.ndarray,
    tris: np.ndarray,
    vnorms: np.ndarray,
    vnorm_tris: np.ndarray,
    cut_n: np.ndarray,
    cut_d: np.ndarray,
    cut_min: np.ndarray,
    cut_max: np.ndarray,
    other_prim,
    other_world_to_local: np.ndarray,
    other_bb_min: np.ndarray,
    other_bb_max: np.ndarray,
    keep_inside: bool,
    flip_output: bool,
    prune_outside_other_bb: bool,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Split triangles of one CSG operand against the overlapping cutting planes
    of the other operand, then classify each resulting fragment using Raysect's
    exact analytic `other_prim.contains(pt)`.
    """
    out_tri_pts: List[np.ndarray] = []
    out_tri_nrm: List[np.ndarray] = []
    pad = 1e-6

    lin_inv = other_world_to_local[:3, :3]
    tr_inv = other_world_to_local[:3, 3]

    def _other_contains(pt_local: np.ndarray) -> bool:
        p = lin_inv @ pt_local + tr_inv
        return bool(other_prim.contains(Point3D(float(p[0]), float(p[1]), float(p[2]))))

    n_planes = len(cut_n)

    for ti in range(len(tris)):
        t_idx = tris[ti]
        n_idx = vnorm_tris[ti]
        p0 = verts[t_idx]
        n0 = vnorms[n_idx]

        # Geometric face normal for coplanar tie-breaking
        g_vec = np.cross(p0[1] - p0[0], p0[2] - p0[0])
        g_len = float(np.linalg.norm(g_vec))
        if g_len < 1e-16:
            continue
        g_n = g_vec / g_len

        t_min = p0.min(axis=0)
        t_max = p0.max(axis=0)

        # Fast path: triangle completely outside other primitive's AABB
        if np.any(t_max < other_bb_min - pad) or np.any(t_min > other_bb_max + pad):
            if not keep_inside:
                out_tri_pts.append(p0)
                out_tri_nrm.append(n0)
            continue

        # Start fragment list with this single triangle
        frags: List[Tuple[np.ndarray, np.ndarray]] = [(p0, n0)]

        # If keeping inside only, pre-clip to other_prim's 6 AABB planes first
        # (prevents huge polygons like a 20m clip box from fanning out unnecessarily)
        if prune_outside_other_bb:
            bb_planes = [
                (np.array([1.0, 0.0, 0.0]), float(other_bb_min[0] - pad)),
                (np.array([-1.0, 0.0, 0.0]), float(-(other_bb_max[0] + pad))),
                (np.array([0.0, 1.0, 0.0]), float(other_bb_min[1] - pad)),
                (np.array([0.0, -1.0, 0.0]), float(-(other_bb_max[1] + pad))),
                (np.array([0.0, 0.0, 1.0]), float(other_bb_min[2] - pad)),
                (np.array([0.0, 0.0, -1.0]), float(-(other_bb_max[2] + pad))),
            ]
            for bn, bd in bb_planes:
                nxt = []
                for fp, fn_ in frags:
                    front, _ = _split_polygon_by_plane(fp, fn_, bn, bd)
                    if front is not None:
                        nxt.append(front)
                frags = nxt
                if not frags:
                    break
            if not frags:
                continue

        # Find candidate cutting planes overlapping the triangle AABB
        if n_planes > 0:
            ov = (
                (cut_max[:, 0] >= t_min[0] - pad) & (cut_min[:, 0] <= t_max[0] + pad)
                & (cut_max[:, 1] >= t_min[1] - pad) & (cut_min[:, 1] <= t_max[1] + pad)
                & (cut_max[:, 2] >= t_min[2] - pad) & (cut_min[:, 2] <= t_max[2] + pad)
            )
            cand_planes = np.flatnonzero(ov)
        else:
            cand_planes = np.empty((0,), dtype=np.int64)

        for pi in cand_planes:
            pn = cut_n[pi]
            pd = float(cut_d[pi])
            # Skip coplanar planes
            if abs(float(np.dot(pn, g_n))) > 1.0 - 1e-7:
                continue
            pmin = cut_min[pi]
            pmax = cut_max[pi]

            next_frags: List[Tuple[np.ndarray, np.ndarray]] = []
            for fp, fn_ in frags:
                fmin = fp.min(axis=0)
                fmax = fp.max(axis=0)
                if (
                    fmax[0] < pmin[0] - pad or fmin[0] > pmax[0] + pad
                    or fmax[1] < pmin[1] - pad or fmin[1] > pmax[1] + pad
                    or fmax[2] < pmin[2] - pad or fmin[2] > pmax[2] + pad
                ):
                    next_frags.append((fp, fn_))
                    continue
                front, back = _split_polygon_by_plane(fp, fn_, pn, pd)
                if front is not None:
                    next_frags.append(front)
                if back is not None:
                    next_frags.append(back)
            frags = next_frags

        # Fan-triangulate each convex fragment and classify centroid via Raysect's exact contains()
        for fp, fn_ in frags:
            for k in range(1, len(fp) - 1):
                tri_p = np.array([fp[0], fp[k], fp[k + 1]], dtype=np.float64)
                tri_n = np.array([fn_[0], fn_[k], fn_[k + 1]], dtype=np.float64)
                area2 = float(np.linalg.norm(np.cross(tri_p[1] - tri_p[0], tri_p[2] - tri_p[0])))
                if area2 < 1e-16:
                    continue

                centroid = (tri_p[0] + tri_p[1] + tri_p[2]) * (1.0 / 3.0)
                # Slightly offset inward along face normal for robust classification on coplanar seams
                inside = _other_contains(centroid)
                if inside != keep_inside:
                    # Re-check slightly shifted inward (handles exact boundary coplanarity)
                    inside_in = _other_contains(centroid - 1e-7 * g_n)
                    inside_out = _other_contains(centroid + 1e-7 * g_n)
                    if inside_in == inside_out:
                        inside = inside_in
                if inside == keep_inside:
                    if flip_output:
                        tri_p = tri_p[[0, 2, 1]]
                        tri_n = -tri_n[[0, 2, 1]]
                    out_tri_pts.append(tri_p)
                    out_tri_nrm.append(tri_n)

    return out_tri_pts, out_tri_nrm


def _pack_triangle_soup(
    tri_pts: List[np.ndarray],
    tri_nrms: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not tri_pts:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.uint32),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.uint32),
        )
    n_t = len(tri_pts)
    verts = np.concatenate(tri_pts, axis=0)
    vnorms = np.concatenate(tri_nrms, axis=0)
    idx = np.arange(3 * n_t, dtype=np.uint32).reshape(n_t, 3)
    return verts, idx, vnorms, idx.copy()


def _tessellate_csg(
    prim,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Recursively tessellate Subtract / Intersect / Union in prim's local space."""
    prim_a = prim.primitive_a
    prim_b = prim.primitive_b

    va, ta, vna, vnta, sm_a = _tessellate_local_f64(prim_a)
    vb, tb, vnb, vntb, sm_b = _tessellate_local_f64(prim_b)

    mat_a = _affine_to_4x4(prim_a.transform)
    mat_b = _affine_to_4x4(prim_b.transform)
    ident = np.eye(4, dtype=np.float64)

    va, ta, vna, vnta = _transform_mesh(va, ta, vna, vnta, mat_a)
    vb, tb, vnb, vntb = _transform_mesh(vb, tb, vnb, vntb, mat_b)

    bb_a_min = va.min(axis=0) if len(va) else np.zeros(3)
    bb_a_max = va.max(axis=0) if len(va) else np.zeros(3)
    bb_b_min = vb.min(axis=0) if len(vb) else np.zeros(3)
    bb_b_max = vb.max(axis=0) if len(vb) else np.zeros(3)

    pa_n, pa_d, pa_min, pa_max = _extract_unique_planes_with_aabbs(va, ta)
    pb_n, pb_d, pb_min, pb_max = _extract_unique_planes_with_aabbs(vb, tb)

    if isinstance(prim, Subtract):
        pts_a, nrm_a = _split_and_classify_mesh(
            va, ta, vna, vnta, pb_n, pb_d, pb_min, pb_max,
            prim_b, ident, bb_b_min, bb_b_max,
            keep_inside=False, flip_output=False, prune_outside_other_bb=False,
        )
        pts_b, nrm_b = _split_and_classify_mesh(
            vb, tb, vnb, vntb, pa_n, pa_d, pa_min, pa_max,
            prim_a, ident, bb_a_min, bb_a_max,
            keep_inside=True, flip_output=True, prune_outside_other_bb=True,
        )
    elif isinstance(prim, Intersect):
        pts_a, nrm_a = _split_and_classify_mesh(
            va, ta, vna, vnta, pb_n, pb_d, pb_min, pb_max,
            prim_b, ident, bb_b_min, bb_b_max,
            keep_inside=True, flip_output=False, prune_outside_other_bb=True,
        )
        pts_b, nrm_b = _split_and_classify_mesh(
            vb, tb, vnb, vntb, pa_n, pa_d, pa_min, pa_max,
            prim_a, ident, bb_a_min, bb_a_max,
            keep_inside=True, flip_output=False, prune_outside_other_bb=True,
        )
    elif isinstance(prim, Union):
        pts_a, nrm_a = _split_and_classify_mesh(
            va, ta, vna, vnta, pb_n, pb_d, pb_min, pb_max,
            prim_b, ident, bb_b_min, bb_b_max,
            keep_inside=False, flip_output=False, prune_outside_other_bb=False,
        )
        pts_b, nrm_b = _split_and_classify_mesh(
            vb, tb, vnb, vntb, pa_n, pa_d, pa_min, pa_max,
            prim_a, ident, bb_a_min, bb_a_max,
            keep_inside=False, flip_output=False, prune_outside_other_bb=False,
        )
    else:
        raise TypeError(f"Unsupported CSG primitive: {type(prim).__name__}")

    verts, tris, vnorms, vntris = _pack_triangle_soup(pts_a + pts_b, nrm_a + nrm_b)
    smoothing = 1 if (sm_a or sm_b) else 0
    return verts, tris, vnorms, vntris, smoothing


def _tessellate_local_f64(
    prim,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    if isinstance(prim, Box):
        return tessellate_box(prim)
    if isinstance(prim, Sphere):
        return tessellate_sphere(prim)
    if isinstance(prim, Cylinder):
        return tessellate_cylinder(prim)
    if isinstance(prim, (Subtract, Intersect, Union)):
        return _tessellate_csg(prim)
    raise TypeError(f"Primitive {type(prim).__name__} cannot be tessellated.")


def is_tessellatable_primitive(prim) -> bool:
    """Return True if primitive is a supported analytic or CSG primitive."""
    if isinstance(prim, (Box, Sphere, Cylinder)):
        return True
    if isinstance(prim, (Subtract, Intersect, Union)):
        return is_tessellatable_primitive(prim.primitive_a) and is_tessellatable_primitive(
            prim.primitive_b
        )
    return False


def tessellate_primitive(
    prim,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], int]:
    """
    Tessellate a Raysect analytic/CSG primitive into float32/uint32 GPU buffers:
    ``(verts_f32, tris_u32, vnorms_f32, vnorm_tris_u32, smoothing)``.
    """
    v64, t32, vn64, vnt32, smoothing = _tessellate_local_f64(prim)
    v32 = np.ascontiguousarray(v64, dtype=np.float32)
    t32 = np.ascontiguousarray(t32, dtype=np.uint32)
    if smoothing and vn64 is not None and len(vn64) > 0:
        vn32 = np.ascontiguousarray(vn64, dtype=np.float32)
        vnt32 = np.ascontiguousarray(vnt32, dtype=np.uint32)
    else:
        vn32 = None
        vnt32 = None
    return v32, t32, vn32, vnt32, int(smoothing)
