"""
Backend-agnostic GPU scene compiler for Raysect/CHERAB scenes.

Compiles a Raysect ``World`` containing instanced 3D ``Mesh`` walls and an
optional axisymmetric 2D ``PlasmaMaterial`` (supporting ``TotalRadiatedPower``,
``ExcitationLine``, ``RecombinationLine``, ``ThermalCXLine``, and
``Bremsstrahlung``) into packed, flat NumPy buffers ready for Apple Metal (or
future NVIDIA OptiX / Vulkan) ray-tracing backends.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from raysect.core import AffineMatrix3D, Point3D, Vector3D
from raysect.optical import ConstantSF, Ray, World
from raysect.optical.material import (
    AbsorbingSurface,
    AnisotropicRoughConductor,
    Conductor,
    Dielectric,
    Lambert,
    MeasuredMuellerBRDF,
    PolarisedMixture,
    RoughConductor,
    ThinFilmConductor,
    UniformSurfaceEmitter,
    VolumeTransform,
)
from raysect.optical.material.emitter.inhomogeneous import NumericalIntegrator
from raysect.primitive import Cylinder, Mesh, Sphere, Subtract

from cherab.core.beam.material import BeamMaterial
from cherab.core.plasma.material import PlasmaMaterial
from cherab.tools.emitters import RadiationFunction
from cherab.core.gpu._scene_extract import (
    bake_channel_emissivity,
    bake_radfunc_emissivity,
    bake_spectral_beams_data,
    bake_spectral_plasma_data,
    extract_beam_material_info,
    extract_mesh_kdtree_2d,
    extract_plasma_material_info,
    extract_radfunc_info,
)
from cherab.core.gpu.csg_tessellate import is_tessellatable_primitive, tessellate_primitive

# Material type constants — must match shaders/plasma_trace.metal & optical_trace.metal
MAT_ABSORBING = 0
MAT_ROUGH_CONDUCTOR = 1
MAT_CONDUCTOR = 2
MAT_LAMBERT = 3
MAT_DIELECTRIC = 4
MAT_UNIFORM_EMITTER = 5
MAT_POLARISED_MIXTURE = 6
MAT_THIN_FILM_CONDUCTOR = 7
MAT_ANISOTROPIC_ROUGH_CONDUCTOR = 8
MAT_MEASURED_MUELLER_BRDF = 9

MAX_GPU_CHANNELS = 16


class UnsupportedGPUSceneError(RuntimeError):
    """Raised when a scene uses features not yet supported by the GPU backend."""


@dataclass
class CompiledChannelData:
    """Spectral-channel tables (materials + plasma emissivity) for a specific filter set."""

    n_channels: int
    output_mode: int                  # 0 = summed across channels (1 output), 1 = per-channel
    chan_scales: np.ndarray           # float32[n_channels]
    mat_nk_offsets: np.ndarray        # uint32[Nm]
    nk_table: np.ndarray              # float32[total_entries, 2]
    tri_emissivity: Optional[np.ndarray]  # float32[Nt, n_channels] (or None if no plasma)


@dataclass
class CompiledSpectralData:
    """Full high-resolution spectral tables (full-res NK + per-triangle Doppler/Zeeman lines & continuum + 3D beams)."""

    bins: int
    min_wavelength: float
    max_wavelength: float
    mat_nk_offsets: np.ndarray            # uint32[Nm]
    nk_table: np.ndarray                  # float32[total_entries, 2]
    plasma_spectral: Optional[Dict[str, Any]]
    beam_spectral: Optional[Dict[str, Any]] = None


@dataclass
class CompiledOpticalSlice:
    """Per-material optical constants for a single monochromatic/dispersive slice."""

    min_wavelength: float
    max_wavelength: float
    mat_types: np.ndarray     # uint32[Nm]
    mat_flags: np.ndarray     # uint32[Nm]
    mat_params: np.ndarray    # float32[Nm, 3] = (p0, p1, p2)


@dataclass
class CompiledOpticalSpectrum:
    """Per-material full-spectrum optical constants for 4-bin Hero-Wavelength tracing."""

    min_wavelength: float
    max_wavelength: float
    n_bins: int
    mat_meta: np.ndarray         # uint32[Nm, 2] = (type, flags)
    mat_spec_params: np.ndarray  # float32[Nm, n_bins, 4] = (p0, p1, p2, 0.0)


@dataclass
class CompiledGPUScene:
    """Packed flat arrays representing a compiled Raysect/CHERAB scene for GPU tracing."""

    meshes: List[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]]
    inst_transforms: np.ndarray       # float32[Ni, 3, 4]
    inst_normal_matrices: np.ndarray  # float32[Ni, 3, 3]
    inst_meta: np.ndarray             # uint32[Ni, 4] = (mesh_id, material_id, smoothing, has_vnormals)

    materials: List[Any]              # Unique Raysect Material objects in material_id order
    mat_types: np.ndarray             # uint32[Nm]
    mat_roughness: np.ndarray         # float32[Nm]
    importance_spheres: np.ndarray    # float32[Nimp, 6] = (cx, cy, cz, r, norm_w, cdf)
    has_optical_materials: bool

    plasma: Optional[Dict[str, Any]]
    plasma_material: Optional[PlasmaMaterial]
    plasma_cell_map: Optional[np.ndarray]
    beam_materials: List[BeamMaterial]
    topology_key: Tuple[Any, ...]
    radfunc_info: Optional[Dict[str, Any]] = None


def _extract_volume_transform_inv(vt: VolumeTransform) -> AffineMatrix3D:
    """Return ``vt._transform_inv`` even on Raysect builds where ``VolumeTransform.transform`` returns None."""
    tf = vt.transform
    if tf is not None:
        return tf.inverse()

    # Upstream Raysect bug: VolumeTransform.transform getter returns None.
    # Recover _transform_inv cleanly via VolumeTransform.evaluate_volume on 4 basis points.
    from raysect.optical.material import Material as _RaysectMaterial

    captured: List[Point3D] = []

    class _ProbeMaterial(_RaysectMaterial):
        def evaluate_volume(self, spectrum, world, ray, primitive, start_point, end_point, w2p, p2w):
            captured.append(start_point)
            captured.append(end_point)
            return spectrum

    orig_mat = vt.material
    ident = AffineMatrix3D()
    probe = _ProbeMaterial()
    try:
        vt.material = probe
        vt.evaluate_volume(None, None, None, None, Point3D(0.0, 0.0, 0.0), Point3D(1.0, 0.0, 0.0), ident, ident)
        vt.evaluate_volume(None, None, None, None, Point3D(0.0, 1.0, 0.0), Point3D(0.0, 0.0, 1.0), ident, ident)
    finally:
        vt.material = orig_mat

    p0, px, py, pz = captured
    vx = p0.vector_to(px)
    vy = p0.vector_to(py)
    vz = p0.vector_to(pz)
    return AffineMatrix3D(
        [
            [vx.x, vy.x, vz.x, p0.x],
            [vx.y, vy.y, vz.y, p0.y],
            [vx.z, vy.z, vz.z, p0.z],
            [0.0,  0.0,  0.0,  1.0],
        ]
    )


def _affine_to_3x4(mat: AffineMatrix3D) -> np.ndarray:
    return np.array(
        [
            [mat[0, 0], mat[0, 1], mat[0, 2], mat[0, 3]],
            [mat[1, 0], mat[1, 1], mat[1, 2], mat[1, 3]],
            [mat[2, 0], mat[2, 1], mat[2, 2], mat[2, 3]],
        ],
        dtype=np.float64,
    )


def _affine_key(mat: Optional[AffineMatrix3D]) -> Optional[Tuple[float, ...]]:
    if mat is None:
        return None
    return (
        mat[0, 0], mat[0, 1], mat[0, 2], mat[0, 3],
        mat[1, 0], mat[1, 1], mat[1, 2], mat[1, 3],
        mat[2, 0], mat[2, 1], mat[2, 2], mat[2, 3],
    )


def _primitive_geometry_key(prim) -> Tuple:
    cls_name = type(prim).__name__
    if hasattr(prim, "data") and isinstance(prim, Mesh):
        data = prim.data
        verts = data.vertices
        tris = data.triangles
        v_ends = (
            (
                float(verts[0, 0]), float(verts[0, 1]), float(verts[0, 2]),
                float(verts[-1, 0]), float(verts[-1, 1]), float(verts[-1, 2]),
            )
            if len(verts) > 0
            else ()
        )
        return (cls_name, id(data), verts.shape, tris.shape, bool(data.smoothing), id(data.vertex_normals), v_ends)
    if cls_name == "Sphere":
        return (cls_name, float(prim.radius))
    if cls_name == "Cylinder":
        return (cls_name, float(prim.radius), float(prim.height))
    if cls_name == "Box":
        lo, hi = prim.lower, prim.upper
        return (
            cls_name,
            (float(lo.x), float(lo.y), float(lo.z)),
            (float(hi.x), float(hi.y), float(hi.z)),
        )
    if cls_name == "Cone":
        return (cls_name, float(prim.radius), float(prim.height))
    if hasattr(prim, "primitive_a") and hasattr(prim, "primitive_b"):
        pa = prim.primitive_a
        pb = prim.primitive_b
        return (
            cls_name,
            _primitive_geometry_key(pa),
            _affine_key(pa.transform),
            _primitive_geometry_key(pb),
            _affine_key(pb.transform),
        )
    return (cls_name,)


def _geometry_roughness(mat) -> float:
    """Roughness lives in the native scene handle, outside the spectral tables."""
    if isinstance(mat, (RoughConductor, ThinFilmConductor)):
        return float(mat.roughness)
    if isinstance(mat, PolarisedMixture):
        return float(mat._roughness_x)
    if isinstance(mat, AnisotropicRoughConductor):
        return float(mat.roughness_x)
    if isinstance(mat, MeasuredMuellerBRDF):
        return float(mat.lobe_roughness)
    return 0.0


def spectral_material_grid(min_wavelength, max_wavelength):
    """Padded optical-constant grid shared by the spectral compiler and cache."""
    knots = 32
    half_step = (max_wavelength - min_wavelength) / (2 * (knots - 1))
    return max(1.0, min_wavelength - half_step), max_wavelength + half_step, knots


def _array_key(values):
    if values is None:
        return None
    array = np.ascontiguousarray(values)
    return array.shape, array.dtype.str, hashlib.blake2b(memoryview(array), digest_size=16).digest()


def surface_materials_state_key(materials, w0, w1, bins, *, spectral=False):
    """Snapshot mutable optical inputs on this table's grid. None selects slice averages."""
    # Spectral tables cast samples before packing. Channel filters still operate
    # in double precision, so only round the spectral grid here.
    if spectral:
        w0, w1, bins = spectral_material_grid(w0, w1)

    def samples(sf):
        values = sf.sample(w0, w1, bins if bins is not None else 1)
        return _array_key(np.asarray(values, dtype=np.float32) if spectral else values)

    def spectrum(sf):
        if sf is None:
            return None
        if bins is None:
            return float(sf.average(w0, w1))
        return samples(sf)

    def state(mat):
        # Material identity and geometry-baked parameters are in world_topology_key.
        if isinstance(mat, (RoughConductor, Conductor)):
            return spectrum(mat.index), spectrum(mat.extinction)
        if isinstance(mat, Lambert):
            return samples(mat.reflectivity)
        if isinstance(mat, Dielectric):
            if spectral:
                return spectrum(mat.index), spectrum(mat.external_index)
            return (spectrum(mat.index), spectrum(mat.external_index),
                    spectrum(mat.transmission), mat.transmission_only)
        if isinstance(mat, UniformSurfaceEmitter):
            return float(mat.scale), spectrum(mat.emission_spectrum)
        if isinstance(mat, PolarisedMixture):
            return (spectrum(mat.index), spectrum(mat.extinction), mat.specular_fraction,
                    mat.diffuse_albedo, mat.depolarisation)
        if isinstance(mat, ThinFilmConductor):
            return (spectrum(mat.index), spectrum(mat.extinction), spectrum(mat.film_index),
                    spectrum(mat.film_extinction), mat.thickness_nm)
        if isinstance(mat, AnisotropicRoughConductor):
            tangent = mat.tangent
            axis = None if tangent is None else (tangent.x, tangent.y, tangent.z)
            return (spectrum(mat.index), spectrum(mat.extinction), mat.roughness_y,
                    mat.depolarisation, axis)
        if isinstance(mat, MeasuredMuellerBRDF):
            return (mat.lobe_weight, _array_key(mat.wavelengths), _array_key(mat.theta_i),
                    _array_key(mat.theta_o), _array_key(mat.delta_phi), _array_key(mat.mueller_table))
        return None

    return tuple(state(mat) for mat in materials)


def world_topology_key(world) -> Tuple:
    """
    Build a fast cache key capturing scene topology, primitive world transforms,
    primitive geometry parameters, and geometry-baked material properties.
    """
    topo_items = []
    for prim in world.primitives:
        mat = prim.material
        mat_name = type(mat).__name__
        tf_key = _affine_key(prim.to_root())
        geom_key = _primitive_geometry_key(prim)
        if mat_name == "PlasmaMaterial":
            plasma_node = getattr(mat, "plasma", None)
            p_tf_key = _affine_key(plasma_node.to_local()) if plasma_node is not None else None
            topo_items.append(("plasma", id(prim), id(mat), tf_key, geom_key, p_tf_key))
        elif mat_name == "BeamMaterial":
            topo_items.append(("beam", id(prim), id(mat), tf_key, geom_key))
        elif mat_name == "RadiationFunction":
            topo_items.append(("radfunc", id(prim), id(mat), id(mat.radiation_function), tf_key, geom_key))
        elif mat_name == "VolumeTransform" and type(mat.material).__name__ == "RadiationFunction":
            vt_tf = mat.transform
            vt_tf_key = _affine_key(vt_tf) if vt_tf is not None else _affine_key(_extract_volume_transform_inv(mat))
            topo_items.append(
                ("radfunc", id(prim), id(mat), id(mat.material), id(mat.material.radiation_function), tf_key, geom_key, vt_tf_key)
            )
        else:
            rough = _geometry_roughness(mat)
            imp = float(getattr(mat, "importance", 0.0))
            topo_items.append(("surf", id(prim), id(mat), tf_key, geom_key, rough, imp))
    return tuple(topo_items)


def _sample_lambert_albedo(mat: Lambert, min_wl: float, max_wl: float, bins: int) -> np.ndarray:
    """Extract Lambert spectral reflectivity [0, 1] across the slice using public Raysect API."""
    probe_world = World()
    Sphere(1.0, parent=probe_world, material=UniformSurfaceEmitter(ConstantSF(1.0)))
    probe_ray = Ray(Point3D(0.0, 0.0, 0.0), Vector3D(0.0, 0.0, 1.0), min_wl, max_wl, bins)
    spec = mat.evaluate_shading(
        probe_world,
        probe_ray,
        Vector3D(0.0, 0.0, 1.0),
        Vector3D(0.0, 0.0, 1.0),
        Point3D(0.0, 0.0, 0.0),
        Point3D(0.0, 0.0, 0.0),
        False,
        AffineMatrix3D(),
        AffineMatrix3D(),
        None,
    )
    return np.asarray(spec.samples, dtype=np.float64) * math.pi


def _precompute_triangle_edge_lines(verts_2d: np.ndarray, tris_2d: np.ndarray) -> np.ndarray:
    """
    Precompute the 3 inward-facing unit edge line equations (nr, nz, c, 0) per 2D triangle
    in float64 and pack as contiguous float32[Nt * 3, 4]:
      - edge 0: (v1, v2) inward toward v0 (matches nbrs_2d[t, 0])
      - edge 1: (v2, v0) inward toward v1 (matches nbrs_2d[t, 1])
      - edge 2: (v0, v1) inward toward v2 (matches nbrs_2d[t, 2])
    Eliminates 3x rsqrt + cross/dot per 2D triangle step on GPU.
    """
    nt = len(tris_2d)
    v = verts_2d.astype(np.float64)
    v0 = v[tris_2d[:, 0]]
    v1 = v[tris_2d[:, 1]]
    v2 = v[tris_2d[:, 2]]
    out = np.zeros((nt, 3, 4), dtype=np.float32)

    for e_idx, (va, vb, vc) in enumerate([(v1, v2, v0), (v2, v0, v1), (v0, v1, v2)]):
        ex = vb[:, 0] - va[:, 0]
        ey = vb[:, 1] - va[:, 1]
        nx = -ey
        ny = ex
        flip = (nx * (vc[:, 0] - va[:, 0]) + ny * (vc[:, 1] - va[:, 1])) < 0.0
        nx = np.where(flip, -nx, nx)
        ny = np.where(flip, -ny, ny)
        inv_len = 1.0 / np.sqrt(np.maximum(1e-30, nx * nx + ny * ny))
        nx *= inv_len
        ny *= inv_len
        c = nx * va[:, 0] + ny * va[:, 1]
        out[:, e_idx, 0] = nx.astype(np.float32)
        out[:, e_idx, 1] = ny.astype(np.float32)
        out[:, e_idx, 2] = c.astype(np.float32)

    return np.ascontiguousarray(out.reshape(nt * 3, 4), dtype=np.float32)


def _extract_cylinder_bounds_in_plasma_space(
    geom, local_to_plasma: Optional[AffineMatrix3D]
) -> Tuple[float, float, float, float]:
    cyl_r_in = 0.0
    if isinstance(geom, Cylinder):
        outer = geom
        outer_to_geom = AffineMatrix3D()
    elif isinstance(geom, Subtract) and isinstance(geom.primitive_a, Cylinder):
        outer = geom.primitive_a
        outer_to_geom = outer.transform
        if isinstance(geom.primitive_b, Cylinder):
            cyl_r_in = float(geom.primitive_b.radius)
    else:
        raise UnsupportedGPUSceneError(
            f"Unsupported plasma bounding geometry: {type(geom).__name__}. "
            "GPU backend currently supports Cylinder or Subtract(Cylinder, Cylinder)."
        )

    tf = local_to_plasma * outer_to_geom if local_to_plasma is not None else outer_to_geom
    m = _affine_to_3x4(tf)

    if (
        abs(m[0, 2]) > 1e-6
        or abs(m[1, 2]) > 1e-6
        or abs(m[2, 0]) > 1e-6
        or abs(m[2, 1]) > 1e-6
        or abs(m[2, 2] - 1.0) > 1e-6
        or abs(m[0, 3]) > 1e-6
        or abs(m[1, 3]) > 1e-6
    ):
        raise UnsupportedGPUSceneError(
            "Plasma bounding Cylinder must be Z-aligned and centered on the Z-axis in plasma space."
        )

    tz = float(m[2, 3])
    return float(outer.radius), cyl_r_in, tz, tz + float(outer.height)


def _build_2d_uniform_csr_grid(
    verts_2d: np.ndarray,
    tris_2d: np.ndarray,
    r_min: float,
    r_max: float,
    z_min: float,
    z_max: float,
    grid_dim: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    nt = tris_2d.shape[0]
    v = verts_2d[tris_2d]
    tri_r_min = v[:, :, 0].min(axis=1)
    tri_r_max = v[:, :, 0].max(axis=1)
    tri_z_min = v[:, :, 1].min(axis=1)
    tri_z_max = v[:, :, 1].max(axis=1)

    dr = max(r_max - r_min, 1e-12)
    dz = max(z_max - z_min, 1e-12)
    inv_dx = grid_dim / dr
    inv_dy = grid_dim / dz
    eps_r = 1e-5 * (dr / grid_dim)
    eps_z = 1e-5 * (dz / grid_dim)

    ix0 = np.clip(np.floor((tri_r_min - eps_r - r_min) * inv_dx).astype(np.int32), 0, grid_dim - 1)
    ix1 = np.clip(np.floor((tri_r_max + eps_r - r_min) * inv_dx).astype(np.int32), 0, grid_dim - 1)
    iy0 = np.clip(np.floor((tri_z_min - eps_z - z_min) * inv_dy).astype(np.int32), 0, grid_dim - 1)
    iy1 = np.clip(np.floor((tri_z_max + eps_z - z_min) * inv_dy).astype(np.int32), 0, grid_dim - 1)

    n_cells = grid_dim * grid_dim
    counts = np.zeros(n_cells, dtype=np.uint32)
    for t in range(nt):
        x0, x1 = int(ix0[t]), int(ix1[t])
        y0, y1 = int(iy0[t]), int(iy1[t])
        for iy in range(y0, y1 + 1):
            row = iy * grid_dim
            counts[row + x0 : row + x1 + 1] += 1

    offsets = np.empty(n_cells + 1, dtype=np.uint32)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])

    total_refs = int(offsets[n_cells])
    grid_tris = np.empty(max(total_refs, 1), dtype=np.int32)
    if total_refs == 0:
        grid_tris[0] = -1
        return offsets, grid_tris

    cursor = offsets[:-1].copy()
    for t in range(nt):
        x0, x1 = int(ix0[t]), int(ix1[t])
        y0, y1 = int(iy0[t]), int(iy1[t])
        for iy in range(y0, y1 + 1):
            row = iy * grid_dim
            for ix in range(x0, x1 + 1):
                c = row + ix
                pos = cursor[c]
                grid_tris[pos] = t
                cursor[c] = pos + 1

    return offsets, grid_tris


def _build_boundary_edges_and_grid(
    verts_2d: np.ndarray,
    tris_2d: np.ndarray,
    nbrs_2d: np.ndarray,
    r_min: float,
    r_max: float,
    z_min: float,
    z_max: float,
    bgrid_dim: int = 64,
):
    edge_pairs = ((1, 2, 0), (2, 0, 1), (0, 1, 2))
    b_indices = np.argwhere(nbrs_2d < 0)
    nb = len(b_indices)

    if nb == 0:
        return (
            np.zeros((1, 4), dtype=np.float32),
            np.zeros((1, 4), dtype=np.float32),
            np.array([-1], dtype=np.int32),
            np.zeros(bgrid_dim * bgrid_dim + 1, dtype=np.uint32),
            np.array([-1], dtype=np.int32),
        )

    p01 = np.empty((nb, 4), dtype=np.float32)
    nc = np.empty((nb, 4), dtype=np.float32)
    owner = np.empty(nb, dtype=np.int32)

    dr = max(r_max - r_min, 1e-12)
    dz = max(z_max - z_min, 1e-12)
    inv_dx = bgrid_dim / dr
    inv_dy = bgrid_dim / dz
    eps_r = 1e-4 * (dr / bgrid_dim)
    eps_z = 1e-4 * (dz / bgrid_dim)

    ix0 = np.empty(nb, dtype=np.int32)
    ix1 = np.empty(nb, dtype=np.int32)
    iy0 = np.empty(nb, dtype=np.int32)
    iy1 = np.empty(nb, dtype=np.int32)

    for i in range(nb):
        tid = int(b_indices[i, 0])
        e = int(b_indices[i, 1])
        ia, ib, ic = edge_pairs[e]
        va = verts_2d[tris_2d[tid, ia]].astype(np.float64)
        vb = verts_2d[tris_2d[tid, ib]].astype(np.float64)
        vc = verts_2d[tris_2d[tid, ic]].astype(np.float64)

        ev = vb - va
        seg_len2 = float(ev[0] * ev[0] + ev[1] * ev[1])
        n = np.array([-ev[1], ev[0]], dtype=np.float64)
        if n[0] * (vc[0] - va[0]) + n[1] * (vc[1] - va[1]) < 0.0:
            n = -n
        n_len = math.hypot(n[0], n[1])
        if n_len > 1e-15:
            n /= n_len
        c_val = float(n[0] * va[0] + n[1] * va[1])

        p01[i, 0] = va[0]
        p01[i, 1] = va[1]
        p01[i, 2] = vb[0]
        p01[i, 3] = vb[1]
        nc[i, 0] = n[0]
        nc[i, 1] = n[1]
        nc[i, 2] = c_val
        nc[i, 3] = seg_len2
        owner[i] = tid

        er0 = min(va[0], vb[0])
        er1 = max(va[0], vb[0])
        ez0 = min(va[1], vb[1])
        ez1 = max(va[1], vb[1])
        ix0[i] = max(0, min(bgrid_dim - 1, int(math.floor((er0 - eps_r - r_min) * inv_dx))))
        ix1[i] = max(0, min(bgrid_dim - 1, int(math.floor((er1 + eps_r - r_min) * inv_dx))))
        iy0[i] = max(0, min(bgrid_dim - 1, int(math.floor((ez0 - eps_z - z_min) * inv_dy))))
        iy1[i] = max(0, min(bgrid_dim - 1, int(math.floor((ez1 + eps_z - z_min) * inv_dy))))

    n_cells = bgrid_dim * bgrid_dim
    counts = np.zeros(n_cells, dtype=np.uint32)
    for i in range(nb):
        x0, x1 = int(ix0[i]), int(ix1[i])
        y0, y1 = int(iy0[i]), int(iy1[i])
        for iy in range(y0, y1 + 1):
            row = iy * bgrid_dim
            counts[row + x0 : row + x1 + 1] += 1

    boff = np.empty(n_cells + 1, dtype=np.uint32)
    boff[0] = 0
    np.cumsum(counts, out=boff[1:])
    total_refs = int(boff[n_cells])
    bedges = np.empty(max(total_refs, 1), dtype=np.int32)
    if total_refs == 0:
        bedges[0] = -1
        return p01, nc, owner, boff, bedges

    cursor = boff[:-1].copy()
    for i in range(nb):
        x0, x1 = int(ix0[i]), int(ix1[i])
        y0, y1 = int(iy0[i]), int(iy1[i])
        for iy in range(y0, y1 + 1):
            row = iy * bgrid_dim
            for ix in range(x0, x1 + 1):
                c = row + ix
                pos = cursor[c]
                bedges[pos] = i
                cursor[c] = pos + 1

    return p01, nc, owner, boff, bedges


def _weighted_channel_constant(
    vals: np.ndarray,
    filter_w: np.ndarray,
    allow_channel_avg: bool,
    label: str,
) -> float:
    """Compute filter-weighted average of an optical constant and guard broadband variation."""
    mask = filter_w > 0.0
    if not np.any(mask):
        return 0.0
    w = filter_w[mask]
    v = vals[mask]
    w_sum = float(w.sum())
    avg = float(np.dot(v, w) / w_sum)
    if not allow_channel_avg and v.size > 1:
        spread = float(v.max() - v.min()) / max(abs(avg), 1e-12)
        if spread > 0.05:
            raise UnsupportedGPUSceneError(
                f"Material {label} varies by {spread * 100.0:.1f}% across filter channel "
                "(> 5%). Use narrower filters, <= 16 spectral bins per slice, or set "
                "MetalEngine(allow_channel_avg=True)."
            )
    return avg


class GPUSceneCompiler:
    """Compiles Raysect ``World`` geometry and spectral-channel tables for GPU tracing."""

    def __init__(self, grid_dim: int = 128):
        self.grid_dim = int(grid_dim)

    def compile_geometry(self, world: World) -> CompiledGPUScene:
        """Compile wavelength-independent 3D wall geometry and 2D axisymmetric plasma topology."""
        mesh_id_map: Dict[int, int] = {}
        meshes: List[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]] = []
        mesh_has_vnorms: List[int] = []

        mat_id_map: Dict[int, int] = {}
        materials: List[Any] = []
        mat_types_list: List[int] = []

        inst_tf_list: List[np.ndarray] = []
        inst_nmat_list: List[np.ndarray] = []
        inst_meta_list: List[Tuple[int, int, int, int]] = []

        plasma_prim = None
        radfunc_prim = None
        radfunc_mat = None
        radfunc_local_to_fn = None
        beam_materials: List[BeamMaterial] = []
        topo_items = []
        imp_list: List[Tuple[float, float, float, float, float]] = []
        has_optical_materials = False

        for prim in world.primitives:
            mat = prim.material
            if isinstance(mat, PlasmaMaterial):
                if plasma_prim is not None or radfunc_prim is not None:
                    raise UnsupportedGPUSceneError(
                        "GPU backend currently supports at most one axisymmetric plasma/radiation volume per World."
                    )
                plasma_prim = prim
                topo_items.append(("plasma", id(prim), id(mat)))
                continue

            if isinstance(mat, RadiationFunction) or (
                isinstance(mat, VolumeTransform) and isinstance(mat.material, RadiationFunction)
            ):
                if plasma_prim is not None or radfunc_prim is not None:
                    raise UnsupportedGPUSceneError(
                        "GPU backend currently supports at most one axisymmetric plasma/radiation volume per World."
                    )
                radfunc_prim = prim
                if isinstance(mat, VolumeTransform):
                    radfunc_mat = mat.material
                    radfunc_local_to_fn = _extract_volume_transform_inv(mat)
                else:
                    radfunc_mat = mat
                    radfunc_local_to_fn = AffineMatrix3D()
                topo_items.append(("radfunc", id(prim), id(mat)))
                continue

            if isinstance(mat, BeamMaterial):
                binfo = extract_beam_material_info(mat)
                if not binfo["all_supported"]:
                    raise UnsupportedGPUSceneError(binfo.get("reason", "Unsupported BeamMaterial for GPU backend."))
                beam_materials.append(mat)
                topo_items.append(("beam", id(prim), id(mat)))
                continue

            if isinstance(prim, Mesh):
                data = prim.data
                data_key = id(data)
                if data_key not in mesh_id_map:
                    verts = np.ascontiguousarray(data.vertices, dtype=np.float32)
                    raw_tris = np.asarray(data.triangles)
                    if raw_tris.ndim != 2 or raw_tris.shape[1] < 3:
                        raise UnsupportedGPUSceneError("MeshData.triangles has invalid shape.")
                    tris = np.ascontiguousarray(raw_tris[:, 0:3], dtype=np.uint32)

                    has_vn = 0
                    vnorms = None
                    vnorm_tris = None
                    if (
                        data.vertex_normals is not None
                        and len(data.vertex_normals) > 0
                        and raw_tris.shape[1] >= 6
                    ):
                        vnorms = np.ascontiguousarray(data.vertex_normals, dtype=np.float32)
                        vnorm_tris = np.ascontiguousarray(raw_tris[:, 3:6], dtype=np.uint32)
                        has_vn = 1

                    mesh_id_map[data_key] = len(meshes)
                    meshes.append((verts, tris, vnorms, vnorm_tris))
                    mesh_has_vnorms.append(has_vn)

                mesh_id = mesh_id_map[data_key]
                has_vn = mesh_has_vnorms[mesh_id]
                smoothing = 1 if data.smoothing else 0
                topo_tag = ("mesh", id(prim), data_key, id(mat))
            elif is_tessellatable_primitive(prim):
                verts, tris, vnorms, vnorm_tris, smoothing = tessellate_primitive(prim)
                if len(tris) == 0:
                    continue
                has_vn = 1 if (vnorms is not None and vnorm_tris is not None) else 0
                mesh_id = len(meshes)
                meshes.append((verts, tris, vnorms, vnorm_tris))
                mesh_has_vnorms.append(has_vn)
                topo_tag = ("prim", id(prim), id(mat))
            else:
                raise UnsupportedGPUSceneError(
                    f"Unsupported primitive type for GPU backend: {type(prim).__name__}. "
                    "Supported primitives: Mesh, Box, Sphere, Cylinder, Subtract, Intersect, Union, "
                    "and axisymmetric PlasmaMaterial volumes."
                )

            mat_key = id(mat)
            if mat_key not in mat_id_map:
                if isinstance(mat, AbsorbingSurface):
                    mat_types_list.append(MAT_ABSORBING)
                elif isinstance(mat, RoughConductor):
                    mat_types_list.append(MAT_ROUGH_CONDUCTOR)
                elif isinstance(mat, Conductor):
                    mat_types_list.append(MAT_CONDUCTOR)
                elif isinstance(mat, Lambert):
                    mat_types_list.append(MAT_LAMBERT)
                elif isinstance(mat, Dielectric):
                    mat_types_list.append(MAT_DIELECTRIC)
                    has_optical_materials = True
                elif isinstance(mat, UniformSurfaceEmitter):
                    mat_types_list.append(MAT_UNIFORM_EMITTER)
                    has_optical_materials = True
                elif isinstance(mat, PolarisedMixture):
                    mat_types_list.append(MAT_POLARISED_MIXTURE)
                    has_optical_materials = True
                elif isinstance(mat, ThinFilmConductor):
                    mat_types_list.append(MAT_THIN_FILM_CONDUCTOR)
                    has_optical_materials = True
                elif isinstance(mat, AnisotropicRoughConductor):
                    mat_types_list.append(MAT_ANISOTROPIC_ROUGH_CONDUCTOR)
                    has_optical_materials = True
                elif isinstance(mat, MeasuredMuellerBRDF):
                    mat_types_list.append(MAT_MEASURED_MUELLER_BRDF)
                    has_optical_materials = True
                else:
                    raise UnsupportedGPUSceneError(
                        f"Unsupported material type for GPU backend: {type(mat).__name__}."
                    )
                materials.append(mat)
                mat_id_map[mat_key] = len(materials) - 1

            mat_id = mat_id_map[mat_key]

            # Record bounding sphere for ImportanceManager MIS if importance > 0
            imp_w = float(getattr(mat, "importance", 0.0))
            if imp_w > 0.0:
                bs = prim.bounding_sphere()
                imp_list.append(
                    (float(bs.centre.x), float(bs.centre.y), float(bs.centre.z), float(bs.radius), imp_w)
                )

            m64 = _affine_to_3x4(prim.to_root())
            linear = m64[:, :3]
            try:
                nmat = np.linalg.inv(linear).T
            except np.linalg.LinAlgError as exc:
                raise UnsupportedGPUSceneError("Singular primitive transform matrix.") from exc

            inst_tf_list.append(m64.astype(np.float32))
            inst_nmat_list.append(nmat.astype(np.float32))
            inst_meta_list.append((mesh_id, mat_id, smoothing, has_vn))
            topo_items.append(topo_tag)

        if imp_list:
            total_imp = sum(item[4] for item in imp_list)
            imp_arr = np.zeros((len(imp_list), 6), dtype=np.float32)
            cum = 0.0
            for idx, (cx, cy, cz, rad, w) in enumerate(imp_list):
                nw = w / total_imp
                cum += nw
                imp_arr[idx] = [cx, cy, cz, rad, nw, cum]
            imp_arr[-1, 5] = 1.0
        else:
            imp_arr = np.zeros((0, 6), dtype=np.float32)

        if not meshes:
            dummy_v = np.array(
                [[1e8, 1e8, 1e8], [1e8 + 1.0, 1e8, 1e8], [1e8, 1e8 + 1.0, 1e8]],
                dtype=np.float32,
            )
            dummy_t = np.array([[0, 1, 2]], dtype=np.uint32)
            meshes.append((dummy_v, dummy_t, None, None))
            materials.append(AbsorbingSurface())
            mat_types_list.append(MAT_ABSORBING)
            inst_tf_list.append(np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=np.float32))
            inst_nmat_list.append(np.eye(3, dtype=np.float32))
            inst_meta_list.append((0, 0, 0, 0))

        inst_transforms = np.ascontiguousarray(np.stack(inst_tf_list, axis=0), dtype=np.float32)
        inst_normal_matrices = np.ascontiguousarray(np.stack(inst_nmat_list, axis=0), dtype=np.float32)
        inst_meta = np.ascontiguousarray(np.array(inst_meta_list, dtype=np.uint32))
        mat_types = np.ascontiguousarray(np.array(mat_types_list, dtype=np.uint32))
        mat_roughness = np.array([_geometry_roughness(mat) for mat in materials], dtype=np.float32)

        plasma_dict: Optional[Dict[str, Any]] = None
        plasma_mat: Optional[PlasmaMaterial] = None
        plasma_cell_map: Optional[np.ndarray] = None
        radfunc_info: Optional[Dict[str, Any]] = None

        if plasma_prim is not None:
            plasma_mat = plasma_prim.material
            pinfo = extract_plasma_material_info(plasma_mat)

            if not pinfo["all_supported_models"]:
                model_names = [type(m).__name__ for m in pinfo["models"]]
                raise UnsupportedGPUSceneError(
                    f"Unsupported plasma emission model(s) for GPU backend: {model_names}. "
                    "Supported models: TotalRadiatedPower, ExcitationLine, RecombinationLine, "
                    "ThermalCXLine, Bremsstrahlung."
                )

            kd = pinfo["shared_kdtree"]
            if kd is None or not pinfo["kdtree_zero_outside"] or not pinfo["kdtree_piecewise_constant"]:
                raise UnsupportedGPUSceneError(
                    "GPU backend currently requires a piecewise-constant axisymmetric 2D mesh plasma "
                    "(e.g. SOLPSFunction2D)."
                )
            integrator = pinfo["integrator"]
            if not isinstance(integrator, NumericalIntegrator):
                raise UnsupportedGPUSceneError(
                    f"Unsupported plasma integrator: {type(integrator).__name__}."
                )

            cyl_r_out, cyl_r_in, cyl_z_min, cyl_z_max = _extract_cylinder_bounds_in_plasma_space(
                plasma_prim, pinfo["local_to_plasma"]
            )
            verts_2d, tris_2d, nbrs_2d, (r_min, r_max, z_min, z_max) = extract_mesh_kdtree_2d(kd)
            grid_off, grid_tris = _build_2d_uniform_csr_grid(
                verts_2d, tris_2d, r_min, r_max, z_min, z_max, grid_dim=self.grid_dim
            )
            bgrid_dim = max(16, self.grid_dim // 2)
            bedge_p01, bedge_nc, bedge_tri, bgrid_off, bgrid_edges = _build_boundary_edges_and_grid(
                verts_2d, tris_2d, nbrs_2d, r_min, r_max, z_min, z_max, bgrid_dim=bgrid_dim
            )

            plasma_node = pinfo["plasma"]
            w2p = _affine_to_3x4(plasma_node.to_local()).astype(np.float32)
            plasma_cell_map = pinfo["cell_map"]

            plasma_dict = {
                "verts_2d": verts_2d,
                "tris_2d": tris_2d,
                "nbrs_2d": nbrs_2d,
                "tri_emissivity": np.zeros(len(tris_2d), dtype=np.float32),
                "grid_offsets": grid_off,
                "grid_tris": grid_tris,
                "grid_dim": self.grid_dim,
                "bedge_p01": bedge_p01,
                "bedge_nc": bedge_nc,
                "bedge_tri": bedge_tri,
                "bgrid_offsets": bgrid_off,
                "bgrid_edges": bgrid_edges,
                "bgrid_dim": bgrid_dim,
                "world_to_plasma": np.ascontiguousarray(w2p, dtype=np.float32),
                "cyl_r_out": cyl_r_out,
                "cyl_r_in": cyl_r_in,
                "cyl_z_min": cyl_z_min,
                "cyl_z_max": cyl_z_max,
                "mesh_r_min": float(r_min),
                "mesh_r_max": float(r_max),
                "mesh_z_min": float(z_min),
                "mesh_z_max": float(z_max),
            }
        elif radfunc_prim is not None:
            rinfo = extract_radfunc_info(radfunc_mat.radiation_function)
            kd = rinfo["shared_kdtree"]
            if kd is None or not rinfo["kdtree_zero_outside"] or not rinfo["kdtree_piecewise_constant"]:
                raise UnsupportedGPUSceneError(
                    "GPU backend currently supports RadiationFunction volumes backed by a piecewise-constant "
                    "axisymmetric 2D mesh (e.g. make_solps_emitter / SOLPSFunction2D)."
                )
            cyl_r_out, cyl_r_in, cyl_z_min, cyl_z_max = _extract_cylinder_bounds_in_plasma_space(
                radfunc_prim, radfunc_local_to_fn
            )
            verts_2d, tris_2d, nbrs_2d, (r_min, r_max, z_min, z_max) = extract_mesh_kdtree_2d(kd)
            grid_off, grid_tris = _build_2d_uniform_csr_grid(
                verts_2d, tris_2d, r_min, r_max, z_min, z_max, grid_dim=self.grid_dim
            )
            bgrid_dim = max(16, self.grid_dim // 2)
            bedge_p01, bedge_nc, bedge_tri, bgrid_off, bgrid_edges = _build_boundary_edges_and_grid(
                verts_2d, tris_2d, nbrs_2d, r_min, r_max, z_min, z_max, bgrid_dim=bgrid_dim
            )
            w2fn = _affine_to_3x4(radfunc_local_to_fn * radfunc_prim.to_local()).astype(np.float32)
            radfunc_info = {
                "f2d": rinfo["f2d"],
                "kd": kd,
                "cell_map": rinfo["cell_map"],
                "n_tris": len(tris_2d),
            }
            plasma_dict = {
                "verts_2d": verts_2d,
                "tris_2d": tris_2d,
                "nbrs_2d": nbrs_2d,
                "tri_emissivity": np.zeros(len(tris_2d), dtype=np.float32),
                "grid_offsets": grid_off,
                "grid_tris": grid_tris,
                "grid_dim": self.grid_dim,
                "bedge_p01": bedge_p01,
                "bedge_nc": bedge_nc,
                "bedge_tri": bedge_tri,
                "bgrid_offsets": bgrid_off,
                "bgrid_edges": bgrid_edges,
                "bgrid_dim": bgrid_dim,
                "world_to_plasma": np.ascontiguousarray(w2fn, dtype=np.float32),
                "cyl_r_out": cyl_r_out,
                "cyl_r_in": cyl_r_in,
                "cyl_z_min": cyl_z_min,
                "cyl_z_max": cyl_z_max,
                "mesh_r_min": float(r_min),
                "mesh_r_max": float(r_max),
                "mesh_z_min": float(z_min),
                "mesh_z_max": float(z_max),
            }

        return CompiledGPUScene(
            meshes=meshes,
            inst_transforms=inst_transforms,
            inst_normal_matrices=inst_normal_matrices,
            inst_meta=inst_meta,
            materials=materials,
            mat_types=mat_types,
            mat_roughness=mat_roughness,
            importance_spheres=imp_arr,
            has_optical_materials=has_optical_materials,
            plasma=plasma_dict,
            plasma_material=plasma_mat,
            plasma_cell_map=plasma_cell_map,
            beam_materials=beam_materials,
            topology_key=world_topology_key(world),
            radfunc_info=radfunc_info,
        )

    def compile_channels(
        self,
        scene: CompiledGPUScene,
        min_wavelength: float,
        max_wavelength: float,
        bins: int,
        unique_filters: Sequence[np.ndarray],
        allow_channel_avg: bool = False,
        allow_doppler_band_avg: bool = False,
    ) -> CompiledChannelData:
        """
        Compile material optical tables and plasma channel emissivities for a
        set of unique spectral filter curves (1 <= K <= 16).

        - When ``len(unique_filters) == 1`` and ``bins <= 16``, uses exact
          per-bin tracing (``n_channels = bins``, ``output_mode = 0``), so
          broadband wavelength-dependent wall reflections are exact.
        - Otherwise collapses each filter curve into one GPU channel
          (``n_channels = len(unique_filters)``, ideal for ``Polychromator``
          and narrowband filtered cameras with hundreds/thousands of bins),
          verifying both wall-constant flatness and plasma isotropy across
          each filter window.
        """
        if scene.has_optical_materials:
            raise UnsupportedGPUSceneError(
                "Dielectric / UniformSurfaceEmitter materials are not supported in the plasma channel kernel."
            )
        if scene.beam_materials:
            raise UnsupportedGPUSceneError(
                "3D BeamMaterial volumes use the full spectral GPU kernel."
            )
        k_filters = len(unique_filters)
        if k_filters == 0 or k_filters > MAX_GPU_CHANNELS:
            raise UnsupportedGPUSceneError(
                f"GPU backend supports 1 <= unique filter channels <= {MAX_GPU_CHANNELS} "
                f"(got {k_filters})."
            )
        if scene.has_optical_materials:
            raise UnsupportedGPUSceneError(
                "Dielectric / UniformSurfaceEmitter materials are not supported in the plasma spectral kernel."
            )
        if bins <= 0:
            raise UnsupportedGPUSceneError(f"Invalid spectral bins: {bins}.")

        delta_wl = float(max_wavelength - min_wavelength) / float(bins)
        per_bin_mode = (k_filters == 1 and bins <= MAX_GPU_CHANNELS)

        if per_bin_mode:
            n_channels = bins
            output_mode = 0
            fw0 = np.asarray(unique_filters[0], dtype=np.float64)
            chan_scales = np.ascontiguousarray(fw0 * delta_wl, dtype=np.float32)
            channel_weights = np.eye(bins, dtype=np.float64)
        else:
            n_channels = k_filters
            output_mode = 1 if k_filters > 1 else 0
            chan_scales = np.ones(n_channels, dtype=np.float32)
            channel_weights = np.ascontiguousarray(
                np.stack([np.asarray(f, dtype=np.float64) * delta_wl for f in unique_filters], axis=0),
                dtype=np.float64,
            )

        # Sample wall materials into nk_table (n_channels entries per reflective material)
        mat_nk_offsets = np.zeros(len(scene.materials), dtype=np.uint32)
        nk_chunks: List[np.ndarray] = []
        nk_cursor = 0

        for idx, mat in enumerate(scene.materials):
            if isinstance(mat, AbsorbingSurface):
                mat_nk_offsets[idx] = 0
            elif isinstance(mat, (RoughConductor, Conductor)):
                n_full = np.asarray(mat.index.sample(min_wavelength, max_wavelength, bins), dtype=np.float64)
                k_full = np.asarray(mat.extinction.sample(min_wavelength, max_wavelength, bins), dtype=np.float64)
                if per_bin_mode:
                    nk = np.stack([n_full, k_full], axis=-1).astype(np.float32)
                else:
                    nk = np.zeros((n_channels, 2), dtype=np.float32)
                    for c in range(n_channels):
                        fw = np.asarray(unique_filters[c], dtype=np.float64)
                        nk[c, 0] = _weighted_channel_constant(n_full, fw, allow_channel_avg, "refractive index n")
                        nk[c, 1] = _weighted_channel_constant(k_full, fw, allow_channel_avg, "extinction k")
                mat_nk_offsets[idx] = nk_cursor
                nk_chunks.append(nk)
                nk_cursor += n_channels
            elif isinstance(mat, Lambert):
                alb_full = _sample_lambert_albedo(mat, min_wavelength, max_wavelength, bins)
                if per_bin_mode:
                    nk = np.stack([alb_full, np.zeros_like(alb_full)], axis=-1).astype(np.float32)
                else:
                    nk = np.zeros((n_channels, 2), dtype=np.float32)
                    for c in range(n_channels):
                        fw = np.asarray(unique_filters[c], dtype=np.float64)
                        nk[c, 0] = _weighted_channel_constant(alb_full, fw, allow_channel_avg, "Lambert reflectivity")
                mat_nk_offsets[idx] = nk_cursor
                nk_chunks.append(nk)
                nk_cursor += n_channels

        nk_table = (
            np.ascontiguousarray(np.concatenate(nk_chunks, axis=0), dtype=np.float32)
            if nk_chunks
            else np.zeros((1, 2), dtype=np.float32)
        )

        # Bake plasma channel emissivity (W m^-3 sr^-1) per 2D triangle
        tri_emiss = None
        if scene.plasma_material is not None:
            tri_emiss, is_iso, max_spread = bake_channel_emissivity(
                scene.plasma_material,
                float(min_wavelength),
                float(max_wavelength),
                int(bins),
                channel_weights,
                cell_map=scene.plasma_cell_map,
                check_isotropy=not allow_doppler_band_avg,
                isotropy_tol=0.01,
            )
            if not is_iso:
                raise UnsupportedGPUSceneError(
                    f"Plasma line emission is direction-dependent across the filter window "
                    f"(directional spread {max_spread * 100.0:.2f}% > 1.0%). Falling back to CPU "
                    "for exact directional Doppler/Zeeman line shaping (or set "
                    "MetalEngine(allow_doppler_band_avg=True))."
                )
            tri_emiss = np.ascontiguousarray(tri_emiss, dtype=np.float32)
        elif scene.radfunc_info is not None:
            rf = scene.radfunc_info
            pd_f32 = bake_radfunc_emissivity(rf["f2d"], rf["kd"], rf["cell_map"])
            dw_span = float(max_wavelength) - float(min_wavelength)
            scales = (1.0 / (4.0 * math.pi * dw_span)) * channel_weights.sum(axis=1)
            tri_emiss = np.ascontiguousarray(
                pd_f32.astype(np.float64)[:, None] * scales[None, :],
                dtype=np.float32,
            )

        return CompiledChannelData(
            n_channels=n_channels,
            output_mode=output_mode,
            chan_scales=chan_scales,
            mat_nk_offsets=mat_nk_offsets,
            nk_table=nk_table,
            tri_emissivity=tri_emiss,
        )

    def compile_spectral(
        self,
        scene: CompiledGPUScene,
        min_wavelength: float,
        max_wavelength: float,
        bins: int,
        allow_optical: bool = False,
    ) -> CompiledSpectralData:
        """
        Compile full high-resolution spectral data (arbitrary ``bins``) for
        ``Spectrometer`` / ``SpectralRadiancePipeline0D`` / ``SpectralPowerPipeline0D``
        and Doppler/Zeeman-resolved ``Polychromator`` tracing.
        """
        if scene.has_optical_materials and not allow_optical:
            raise UnsupportedGPUSceneError(
                "Dielectric / UniformSurfaceEmitter / PolarisedMixture / ThinFilmConductor "
                "materials are not supported in the scalar plasma spectral kernel."
            )
        if bins <= 0:
            raise UnsupportedGPUSceneError(f"Invalid spectral bins: {bins}.")

        pad_min, pad_max, n_knots = spectral_material_grid(min_wavelength, max_wavelength)

        mat_nk_offsets = np.zeros(len(scene.materials), dtype=np.uint32)
        nk_chunks: List[np.ndarray] = []
        nk_cursor = 0

        for idx, mat in enumerate(scene.materials):
            if isinstance(mat, AbsorbingSurface):
                mat_nk_offsets[idx] = 0
            elif isinstance(mat, (RoughConductor, Conductor)):
                n_k = np.asarray(mat.index.sample(pad_min, pad_max, n_knots), dtype=np.float32)
                k_k = np.asarray(mat.extinction.sample(pad_min, pad_max, n_knots), dtype=np.float32)
                nk = np.stack([n_k, k_k], axis=-1)
                mat_nk_offsets[idx] = nk_cursor
                nk_chunks.append(nk)
                nk_cursor += n_knots
            elif isinstance(mat, Lambert):
                alb_k = _sample_lambert_albedo(mat, pad_min, pad_max, n_knots).astype(np.float32)
                nk = np.stack([alb_k, np.zeros_like(alb_k)], axis=-1)
                mat_nk_offsets[idx] = nk_cursor
                nk_chunks.append(nk)
                nk_cursor += n_knots
            elif isinstance(mat, Dielectric):
                ni_k = np.asarray(mat.index.sample(pad_min, pad_max, n_knots), dtype=np.float32)
                ne_k = np.asarray(mat.external_index.sample(pad_min, pad_max, n_knots), dtype=np.float32)
                nk = np.stack([ni_k, ne_k], axis=-1)
                mat_nk_offsets[idx] = nk_cursor
                nk_chunks.append(nk)
                nk_cursor += n_knots
            elif isinstance(mat, UniformSurfaceEmitter):
                em_k = np.asarray(mat.emission_spectrum.sample(pad_min, pad_max, n_knots), dtype=np.float32) * np.float32(mat.scale)
                nk = np.stack([em_k, np.zeros_like(em_k)], axis=-1)
                mat_nk_offsets[idx] = nk_cursor
                nk_chunks.append(nk)
                nk_cursor += n_knots
            elif isinstance(mat, PolarisedMixture):
                n_k = np.asarray(mat.index.sample(pad_min, pad_max, n_knots), dtype=np.float32)
                k_k = np.asarray(mat.extinction.sample(pad_min, pad_max, n_knots), dtype=np.float32)
                extra = np.array(
                    [[float(mat.specular_fraction), float(mat.diffuse_albedo)],
                     [float(mat.depolarisation), 0.0]],
                    dtype=np.float32,
                )
                nk = np.concatenate([np.stack([n_k, k_k], axis=-1), extra], axis=0)
                mat_nk_offsets[idx] = nk_cursor
                nk_chunks.append(nk)
                nk_cursor += n_knots + 2
            elif isinstance(mat, ThinFilmConductor):
                n_sub = np.asarray(mat.index.sample(pad_min, pad_max, n_knots), dtype=np.float32)
                k_sub = np.asarray(mat.extinction.sample(pad_min, pad_max, n_knots), dtype=np.float32)
                n_flm = np.asarray(mat.film_index.sample(pad_min, pad_max, n_knots), dtype=np.float32)
                if mat.film_extinction is not None:
                    k_flm = np.asarray(mat.film_extinction.sample(pad_min, pad_max, n_knots), dtype=np.float32)
                else:
                    k_flm = np.zeros(n_knots, dtype=np.float32)
                extra = np.array([[float(mat.thickness_nm), 0.0]], dtype=np.float32)
                nk = np.concatenate(
                    [np.stack([n_sub, k_sub], axis=-1), np.stack([n_flm, k_flm], axis=-1), extra],
                    axis=0,
                )
                mat_nk_offsets[idx] = nk_cursor
                nk_chunks.append(nk)
                nk_cursor += 2 * n_knots + 1
            elif isinstance(mat, AnisotropicRoughConductor):
                n_k = np.asarray(mat.index.sample(pad_min, pad_max, n_knots), dtype=np.float32)
                k_k = np.asarray(mat.extinction.sample(pad_min, pad_max, n_knots), dtype=np.float32)
                if mat.tangent is not None:
                    tx, ty, tz, has_t = float(mat.tangent.x), float(mat.tangent.y), float(mat.tangent.z), 1.0
                else:
                    tx, ty, tz, has_t = 0.0, 0.0, 0.0, 0.0
                extra = np.array(
                    [[float(mat.roughness_y), float(mat.depolarisation)],
                     [tx, ty],
                     [tz, has_t]],
                    dtype=np.float32,
                )
                nk = np.concatenate([np.stack([n_k, k_k], axis=-1), extra], axis=0)
                mat_nk_offsets[idx] = nk_cursor
                nk_chunks.append(nk)
                nk_cursor += n_knots + 3
            elif isinstance(mat, MeasuredMuellerBRDF):
                # Pre-interpolate wavelength dimension to mid-wavelength of spectral window
                wl_mid = 0.5 * (float(min_wavelength) + float(max_wavelength))
                n_ti = int(len(mat.theta_i))
                n_to = int(len(mat.theta_o))
                n_dp = 0 if mat.delta_phi is None else int(len(mat.delta_phi))
                n_dp_eff = max(1, n_dp)

                # Interpolate mueller_table along axis 0 (wavelength)
                wls_t = mat.wavelengths
                if len(wls_t) == 1 or wl_mid <= wls_t[0]:
                    m_mid = mat.mueller_table[0]
                elif wl_mid >= wls_t[-1]:
                    m_mid = mat.mueller_table[-1]
                else:
                    j = int(np.searchsorted(wls_t, wl_mid, side="right")) - 1
                    j = max(0, min(len(wls_t) - 2, j))
                    tw = (wl_mid - wls_t[j]) / (wls_t[j + 1] - wls_t[j])
                    m_mid = (1.0 - tw) * mat.mueller_table[j] + tw * mat.mueller_table[j + 1]

                m_flat = np.ascontiguousarray(m_mid, dtype=np.float32).reshape(n_ti * n_to * n_dp_eff * 8, 2)
                hdr = np.array([[float(n_ti), float(n_to)], [float(n_dp), float(mat.lobe_weight)]], dtype=np.float32)
                g_ti = np.stack([mat.theta_i.astype(np.float32), np.zeros(n_ti, dtype=np.float32)], axis=-1)
                g_to = np.stack([mat.theta_o.astype(np.float32), np.zeros(n_to, dtype=np.float32)], axis=-1)
                parts = [hdr, g_ti, g_to]
                if n_dp > 0:
                    parts.append(np.stack([mat.delta_phi.astype(np.float32), np.zeros(n_dp, dtype=np.float32)], axis=-1))
                parts.append(m_flat)
                nk = np.concatenate(parts, axis=0)
                mat_nk_offsets[idx] = nk_cursor
                nk_chunks.append(nk)
                nk_cursor += int(nk.shape[0])

        nk_table = (
            np.ascontiguousarray(np.concatenate(nk_chunks, axis=0), dtype=np.float32)
            if nk_chunks
            else np.zeros((1, 2), dtype=np.float32)
        )

        plasma_spectral = None
        if scene.plasma_material is not None:
            try:
                plasma_spectral = bake_spectral_plasma_data(
                    scene.plasma_material,
                    float(min_wavelength),
                    float(max_wavelength),
                    cell_map=scene.plasma_cell_map,
                )
            except ValueError as exc:
                raise UnsupportedGPUSceneError(str(exc)) from exc
        elif scene.radfunc_info is not None:
            rf = scene.radfunc_info
            nt = int(rf["n_tris"])
            pd_f32 = bake_radfunc_emissivity(rf["f2d"], rf["kd"], rf["cell_map"])
            dw_span = float(max_wavelength) - float(min_wavelength)
            cont_val = (pd_f32.astype(np.float64) / (4.0 * math.pi * dw_span)).astype(np.float32)
            tri_cont = np.ascontiguousarray(np.repeat(cont_val[:, None], 32, axis=1), dtype=np.float32)
            tri_flags = np.ascontiguousarray(np.where(cont_val > 0.0, 8, 0), dtype=np.uint8)
            plasma_spectral = {
                "n_lines": 0,
                "line_wavelengths": np.zeros(1, dtype=np.float32),
                "line_types": np.zeros(1, dtype=np.uint32),
                "line_pols": np.array([2], dtype=np.uint32),
                "line_alphas": np.zeros(1, dtype=np.float32),
                "line_rad_sigma": np.zeros((nt, 1, 4), dtype=np.float32),
                "line_vel": np.zeros((nt, 1, 4), dtype=np.float32),
                "has_bfield": 0,
                "tri_bfield": np.zeros((nt, 4), dtype=np.float32),
                "has_continuum": 1,
                "tri_cont": tri_cont,
                "tri_flags": tri_flags,
            }

        beam_spectral = None
        if scene.beam_materials:
            try:
                beam_spectral = bake_spectral_beams_data(
                    scene.beam_materials,
                    float(min_wavelength),
                    float(max_wavelength),
                )
            except ValueError as exc:
                raise UnsupportedGPUSceneError(str(exc)) from exc

        return CompiledSpectralData(
            bins=int(bins),
            min_wavelength=float(min_wavelength),
            max_wavelength=float(max_wavelength),
            mat_nk_offsets=mat_nk_offsets,
            nk_table=nk_table,
            plasma_spectral=plasma_spectral,
            beam_spectral=beam_spectral,
        )

    def compile_optical_slice(
        self,
        scene: CompiledGPUScene,
        min_wavelength: float,
        max_wavelength: float,
    ) -> CompiledOpticalSlice:
        """
        Compile per-material optical constants for a monochromatic / dispersive
        slice ``[min_wavelength, max_wavelength]`` for ``optical_trace.metal``.
        """
        n_mats = len(scene.materials)
        mat_types = np.zeros(n_mats, dtype=np.uint32)
        mat_flags = np.zeros(n_mats, dtype=np.uint32)
        mat_params = np.zeros((n_mats, 3), dtype=np.float32)

        w0 = float(min_wavelength)
        w1 = float(max_wavelength)

        for idx, mat in enumerate(scene.materials):
            if isinstance(mat, AbsorbingSurface):
                mat_types[idx] = MAT_ABSORBING
            elif isinstance(mat, RoughConductor):
                mat_types[idx] = MAT_ROUGH_CONDUCTOR
                mat_params[idx, 0] = float(mat.index.average(w0, w1))
                mat_params[idx, 1] = float(mat.extinction.average(w0, w1))
                mat_params[idx, 2] = float(mat.roughness)
            elif isinstance(mat, Conductor):
                mat_types[idx] = MAT_CONDUCTOR
                mat_params[idx, 0] = float(mat.index.average(w0, w1))
                mat_params[idx, 1] = float(mat.extinction.average(w0, w1))
            elif isinstance(mat, Lambert):
                mat_types[idx] = MAT_LAMBERT
                alb = _sample_lambert_albedo(mat, w0, w1, 1)
                mat_params[idx, 0] = float(alb[0])
            elif isinstance(mat, Dielectric):
                mat_types[idx] = MAT_DIELECTRIC
                mat_flags[idx] = 1 if mat.transmission_only else 0
                mat_params[idx, 0] = float(mat.index.average(w0, w1))
                mat_params[idx, 1] = float(mat.external_index.average(w0, w1))
                mat_params[idx, 2] = float(mat.transmission.average(w0, w1))
            elif isinstance(mat, UniformSurfaceEmitter):
                mat_types[idx] = MAT_UNIFORM_EMITTER
                mat_params[idx, 0] = float(mat.emission_spectrum.average(w0, w1)) * float(mat.scale)
            else:
                raise UnsupportedGPUSceneError(
                    f"Unsupported optical material for GPU backend: {type(mat).__name__}."
                )

        return CompiledOpticalSlice(
            min_wavelength=w0,
            max_wavelength=w1,
            mat_types=mat_types,
            mat_flags=mat_flags,
            mat_params=mat_params,
        )

    def compile_optical_spectrum(
        self,
        scene: CompiledGPUScene,
        min_wavelength: float,
        max_wavelength: float,
        n_bins: int,
    ) -> CompiledOpticalSpectrum:
        """
        Compile per-material multi-bin optical constants across ``[min_wavelength, max_wavelength]``
        for the 4-bin Hero-Wavelength GPU kernel (``render_pinhole_optical_hero4``).
        """
        n_mats = len(scene.materials)
        nb = int(n_bins)
        mat_meta = np.zeros((max(n_mats, 1), 2), dtype=np.uint32)
        mat_spec_params = np.zeros((max(n_mats, 1), nb, 4), dtype=np.float32)

        w0 = float(min_wavelength)
        w1 = float(max_wavelength)

        for idx, mat in enumerate(scene.materials):
            if isinstance(mat, AbsorbingSurface):
                mat_meta[idx, 0] = MAT_ABSORBING
            elif isinstance(mat, RoughConductor):
                mat_meta[idx, 0] = MAT_ROUGH_CONDUCTOR
                mat_spec_params[idx, :, 0] = np.asarray(mat.index.sample(w0, w1, nb), dtype=np.float32)
                mat_spec_params[idx, :, 1] = np.asarray(mat.extinction.sample(w0, w1, nb), dtype=np.float32)
                mat_spec_params[idx, :, 2] = float(mat.roughness)
            elif isinstance(mat, Conductor):
                mat_meta[idx, 0] = MAT_CONDUCTOR
                mat_spec_params[idx, :, 0] = np.asarray(mat.index.sample(w0, w1, nb), dtype=np.float32)
                mat_spec_params[idx, :, 1] = np.asarray(mat.extinction.sample(w0, w1, nb), dtype=np.float32)
            elif isinstance(mat, Lambert):
                mat_meta[idx, 0] = MAT_LAMBERT
                mat_spec_params[idx, :, 0] = np.asarray(_sample_lambert_albedo(mat, w0, w1, nb), dtype=np.float32)
            elif isinstance(mat, Dielectric):
                mat_meta[idx, 0] = MAT_DIELECTRIC
                mat_meta[idx, 1] = 1 if mat.transmission_only else 0
                mat_spec_params[idx, :, 0] = np.asarray(mat.index.sample(w0, w1, nb), dtype=np.float32)
                mat_spec_params[idx, :, 1] = np.asarray(mat.external_index.sample(w0, w1, nb), dtype=np.float32)
                mat_spec_params[idx, :, 2] = np.asarray(mat.transmission.sample(w0, w1, nb), dtype=np.float32)
            elif isinstance(mat, UniformSurfaceEmitter):
                mat_meta[idx, 0] = MAT_UNIFORM_EMITTER
                mat_spec_params[idx, :, 0] = (
                    np.asarray(mat.emission_spectrum.sample(w0, w1, nb), dtype=np.float32) * float(mat.scale)
                )
            else:
                raise UnsupportedGPUSceneError(
                    f"Unsupported optical material for GPU backend: {type(mat).__name__}."
                )

        return CompiledOpticalSpectrum(
            min_wavelength=w0,
            max_wavelength=w1,
            n_bins=nb,
            mat_meta=mat_meta,
            mat_spec_params=mat_spec_params,
        )
