# cython: language_level=3

"""
Fast Cython extraction, spectral channel emissivity baking, and bulk-update
helpers for CHERAB GPU rendering backends.
"""

from libc.math cimport sqrt, log, exp, tan, ceil, M_PI
from libc.stdint cimport uint32_t, uint64_t
from libc.string cimport memcpy, memset
import hashlib
import numpy as np
cimport numpy as np
cimport cython

from raysect.core.math.function.float.function2d.interpolate.common cimport MeshKDTree2D
from raysect.core.math.function.float.function3d.constant cimport Constant3D
from raysect.core.math.function.vector3d.function3d.constant import Constant3D as VectorConstant3D
from raysect.optical cimport Point3D, Vector3D, AffineMatrix3D, Spectrum, new_point3d, new_vector3d
from raysect.optical.material.emitter.inhomogeneous cimport NumericalIntegrator
from raysect.optical.observer.base.slice cimport SpectralSlice
from raysect.optical.observer.pipeline.mono.power cimport PowerPipeline0D, PowerPipeline2D
from raysect.optical.observer.pipeline.rgb cimport RGBPipeline2D
from raysect.optical.observer.pipeline.spectral.power cimport SpectralPowerPipeline2D
from raysect.optical.observer.base.observer cimport _ObserverBase

from cherab.core.atomic cimport BeamCXPEC, BeamPopulationRate, BeamEmissionPEC
from cherab.core.beam.node cimport Beam
from cherab.core.beam.material cimport BeamMaterial
from cherab.core.beam.model cimport BeamModel, BeamAttenuator
from cherab.core.distribution cimport DistributionFunction, Maxwellian, ZeroDistribution
from cherab.core.math cimport Function1D, Function2D, Function3D, VectorFunction3D
from cherab.core.math.mappers cimport AxisymmetricMapper, VectorAxisymmetricMapper
from cherab.core.model.attenuator.singleray cimport SingleRayAttenuator
from cherab.core.model.beam.charge_exchange cimport BeamCXLine
from cherab.core.model.beam.beam_emission cimport BeamEmissionLine
from cherab.core.model.lineshape.beam.mse cimport BeamEmissionMultiplet
from cherab.core.model.lineshape.doppler cimport thermal_broadening
from cherab.core.model.lineshape.gaussian cimport GaussianLine
from cherab.core.model.lineshape.zeeman cimport ZeemanTriplet, ParametrisedZeemanTriplet
from cherab.core.model.lineshape.stark cimport StarkBroadenedLine
from cherab.core.model.plasma.total_radiated_power cimport TotalRadiatedPower
from cherab.core.model.plasma.impact_excitation cimport ExcitationLine
from cherab.core.model.plasma.recombination cimport RecombinationLine
from cherab.core.model.plasma.thermal_cx cimport ThermalCXLine
from cherab.core.model.plasma.bremsstrahlung cimport Bremsstrahlung
from cherab.core.plasma cimport Plasma
from cherab.core.plasma.material cimport PlasmaMaterial
from cherab.core.plasma.model cimport PlasmaModel
from cherab.core.species cimport Species
from cherab.core.utility.constants cimport RECIP_4_PI, ELEMENTARY_CHARGE, ATOMIC_MASS, DEGREES_TO_RADIANS, SPEED_OF_LIGHT


cdef bint _is_func3d_const_on_kd(Function3D func3d, MeshKDTree2D kd):
    cdef object f2d
    if func3d is None:
        return True
    if type(func3d) is AxisymmetricMapper:
        f2d = (<AxisymmetricMapper> func3d).function2d
        return getattr(f2d, "_mesh_kdtree", None) is kd and bool(
            getattr(f2d, "_is_piecewise_constant_on_kdtree", False)
        )
    if isinstance(func3d, Constant3D):
        return True
    return False


cdef bint _is_dist_const_on_kd(DistributionFunction dist, MeshKDTree2D kd, bint check_temp):
    cdef Maxwellian mdist
    if dist is None or type(dist) is ZeroDistribution:
        return True
    if type(dist) is Maxwellian:
        mdist = <Maxwellian> dist
        if not _is_func3d_const_on_kd(mdist._density, kd):
            return False
        if check_temp and not _is_func3d_const_on_kd(mdist._temperature, kd):
            return False
        return True
    return False


cdef bint _func3d_shares_cm(Function3D func3d, object cell_map):
    cdef object f2d
    if func3d is None:
        return True
    if type(func3d) is AxisymmetricMapper:
        f2d = (<AxisymmetricMapper> func3d).function2d
        return getattr(f2d, "_mesh_cell_map", None) is cell_map
    if isinstance(func3d, Constant3D):
        return True
    return False


cdef bint _dist_shares_cm(DistributionFunction dist, object cell_map, bint check_temp):
    cdef Maxwellian mdist
    if dist is None or type(dist) is ZeroDistribution:
        return True
    if type(dist) is Maxwellian:
        mdist = <Maxwellian> dist
        if not _func3d_shares_cm(mdist._density, cell_map):
            return False
        if check_temp and not _func3d_shares_cm(mdist._temperature, cell_map):
            return False
        return True
    return False


def extract_mesh_kdtree_2d(MeshKDTree2D kd not None):
    """Extract (verts_2d float32[Nv,2], tris_2d int32[Nt,3], nbrs_2d int32[Nt,3], bounds)."""
    cdef:
        np.ndarray verts_f32
        np.ndarray tris_i32
        np.ndarray nbrs_i32
        int nt = kd._num_triangles

    if kd._neighbors == NULL or nt <= 0:
        raise ValueError("MeshKDTree2D has no triangles or unbuilt neighbor table.")

    verts_f32 = np.ascontiguousarray(kd._vertices, dtype=np.float32)
    tris_i32 = np.ascontiguousarray(kd._triangles, dtype=np.int32)
    nbrs_i32 = np.empty((nt, 3), dtype=np.int32)
    memcpy(nbrs_i32.data, kd._neighbors, <size_t> nt * 3 * sizeof(np.int32_t))

    bb = kd.bounds
    bounds = (float(bb.lower.x), float(bb.upper.x), float(bb.lower.y), float(bb.upper.y))
    return verts_f32, tris_i32, nbrs_i32, bounds


def is_plasma_cache_valid(PlasmaMaterial pm not None):
    """Return True if PlasmaMaterial's internal cache is still valid (no plasma mutation)."""
    return bool(pm._cache_loaded)


cdef void _hash_backing_func(object hasher, object obj):
    """Hash backing NumPy array contents (if any) of a Function3D / VectorFunction3D."""
    cdef object f2d = None, arr = None, st
    if obj is None:
        hasher.update(b"N")
        return
    if isinstance(obj, AxisymmetricMapper):
        f2d = (<AxisymmetricMapper> obj).function2d
    elif isinstance(obj, VectorAxisymmetricMapper):
        f2d = (<VectorAxisymmetricMapper> obj).function2d
    else:
        f2d = obj
    arr = getattr(f2d, "_grid_data", None)
    if arr is None:
        arr = getattr(f2d, "_grid_vectors", None)
    if arr is None:
        arr = getattr(f2d, "_triangle_data", None)
    if arr is None:
        for cand in (f2d, getattr(f2d, "_mesh", None)):
            if cand is not None and hasattr(cand, "__getstate__"):
                try:
                    st = cand.__getstate__()
                    if isinstance(st, tuple) and st and isinstance(st[0], np.ndarray):
                        arr = st[0]
                        break
                except Exception:
                    pass
    if isinstance(arr, np.ndarray):
        c_arr = np.ascontiguousarray(arr)
        hasher.update(f"A:{arr.shape}:{arr.dtype}:".encode("ascii"))
        hasher.update(memoryview(c_arr))
    else:
        hasher.update(f"O:{id(f2d)}:".encode("ascii"))


cdef void _hash_distribution(object hasher, object dist):
    if dist is None:
        hasher.update(b"DN")
        return
    if type(dist) is Maxwellian:
        _hash_backing_func(hasher, (<Maxwellian> dist)._density)
        _hash_backing_func(hasher, (<Maxwellian> dist)._temperature)
        _hash_backing_func(hasher, (<Maxwellian> dist)._velocity)
    else:
        hasher.update(f"D:{id(dist)}:".encode("ascii"))


def plasma_state_key(PlasmaMaterial pm not None):
    """Return a fast content digest of PlasmaMaterial's backing arrays to catch in-place edits."""
    cdef object hasher = hashlib.blake2b(digest_size=16)
    cdef object plasma = pm._plasma
    cdef Species sp
    cdef object m, pwr, zf
    if plasma is None:
        return b""
    _hash_distribution(hasher, plasma.electron_distribution)
    _hash_backing_func(hasher, plasma.b_field)
    for sp in plasma.composition:
        hasher.update(f"S:{sp.element.atomic_number}:{sp.charge}:".encode("ascii"))
        _hash_distribution(hasher, sp.distribution)
    for m in pm._models:
        hasher.update(f"M:{id(m)}:".encode("ascii"))
        pwr = getattr(m, "_power_density", None)
        if pwr is not None:
            _hash_backing_func(hasher, pwr)
        zf = getattr(m, "zeff", None)
        if zf is not None and not isinstance(zf, (int, float)):
            _hash_backing_func(hasher, zf)
    return hasher.digest()


cdef bint _is_solps_line_emitter(object m):
    return (
        type(m).__name__ == "SOLPSLineEmitter"
        and hasattr(m, "_power_density")
        and hasattr(m, "_lineshape")
        and hasattr(m, "_populate_cache")
    )


def extract_radfunc_info(Function3D rad_func not None):
    """Inspect a RadiationFunction's Function3D for piecewise-constant axisymmetric MeshKDTree2D support."""
    cdef object f2d, kd = None, cm_obj = None
    cdef bint piecewise_const = False, zero_outside = False
    if type(rad_func) is AxisymmetricMapper:
        f2d = (<AxisymmetricMapper> rad_func).function2d
        kd = getattr(f2d, "_mesh_kdtree", None)
        piecewise_const = kd is not None and bool(getattr(f2d, "_is_piecewise_constant_on_kdtree", False))
        if piecewise_const:
            zero_outside = bool(getattr(f2d, "_zero_outside_kdtree", False))
            cand_cm = getattr(f2d, "_mesh_cell_map", None)
            if (
                isinstance(cand_cm, np.ndarray)
                and cand_cm.ndim == 1
                and cand_cm.shape[0] == (<MeshKDTree2D> kd)._num_triangles
                and cand_cm.dtype == np.int32
                and cand_cm.flags.c_contiguous
            ):
                cm_obj = cand_cm
    return {
        "shared_kdtree": kd,
        "kdtree_piecewise_constant": bool(piecewise_const),
        "kdtree_zero_outside": bool(zero_outside),
        "cell_map": cm_obj,
        "f2d": f2d if piecewise_const else None,
    }


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
@cython.cdivision(True)
def bake_radfunc_emissivity(Function2D f2d not None, MeshKDTree2D kd not None, object cell_map=None):
    """Evaluate axisymmetric piecewise-constant RadiationFunction power density (W/m^3) per 2D triangle."""
    cdef:
        double[:, ::1] verts_mv = kd._vertices_mv
        np.int32_t[:, ::1] tris_mv = kd._triangles_mv
        np.int32_t[::1] cell_map_mv
        int nt = kd._num_triangles
        int t, i0, i1, i2, cid
        double r, z, val
        np.ndarray emiss_arr = np.zeros(nt, dtype=np.float32)
        float[::1] emiss_mv = emiss_arr
        bint use_cell_cache = (
            cell_map is not None
            and isinstance(cell_map, np.ndarray)
            and cell_map.shape[0] == nt
            and cell_map.dtype == np.int32
        )
        dict cell_cache = {}

    if use_cell_cache:
        cell_map_mv = cell_map

    for t in range(nt):
        if use_cell_cache:
            cid = cell_map_mv[t]
            if cid >= 0 and cid in cell_cache:
                emiss_mv[t] = <float> (<double> cell_cache[cid])
                continue
        i0 = tris_mv[t, 0]
        i1 = tris_mv[t, 1]
        i2 = tris_mv[t, 2]
        r = (verts_mv[i0, 0] + verts_mv[i1, 0] + verts_mv[i2, 0]) * (1.0 / 3.0)
        z = (verts_mv[i0, 1] + verts_mv[i1, 1] + verts_mv[i2, 1]) * (1.0 / 3.0)
        val = f2d.evaluate(r, z)
        if val < 0.0:
            val = 0.0
        emiss_mv[t] = <float> val
        if use_cell_cache and cid >= 0:
            cell_cache[cid] = val

    return emiss_arr


def extract_plasma_material_info(PlasmaMaterial pm not None):
    """Populate PlasmaMaterial cache and return GPU-relevant plasma metadata."""
    cdef:
        MeshKDTree2D kd
        bint all_supported, piecewise_const, has_line_models
        object cm_obj = None
        Species sp

    if not pm._cache_loaded:
        pm._populate_cache()

    all_supported = len(pm._models) > 0 and all(
        (
            type(m) in (TotalRadiatedPower, ExcitationLine, RecombinationLine, ThermalCXLine, Bremsstrahlung)
            or _is_solps_line_emitter(m)
        )
        and (getattr(m, "__dict__", None) is None or "emission" not in m.__dict__)
        for m in pm._models
    )
    has_line_models = any(
        type(m) in (ExcitationLine, RecombinationLine, ThermalCXLine) or _is_solps_line_emitter(m)
        for m in pm._models
    )

    kd = pm._shared_kdtree
    piecewise_const = False
    if kd is not None and all_supported:
        if pm._all_total_radiated_power:
            piecewise_const = bool(pm._kdtree_piecewise_constant)
            cm_obj = pm._cell_map
        else:
            # Verify ne, te, plasma species densities & temperatures, and SOLPSLineEmitter power densities share kd
            piecewise_const = (
                _is_func3d_const_on_kd(pm._ne_func, kd)
                and _is_func3d_const_on_kd(pm._te_func, kd)
            )
            if piecewise_const:
                for sp in pm._plasma.composition:
                    if not _is_dist_const_on_kd(sp.distribution, kd, True):
                        piecewise_const = False
                        break
            if piecewise_const:
                for m in pm._models:
                    if _is_solps_line_emitter(m) and not _is_func3d_const_on_kd(<Function3D> m._power_density, kd):
                        piecewise_const = False
                        break

            if piecewise_const and pm._ne_f2d is not None:
                cand_cm = getattr(pm._ne_f2d, "_mesh_cell_map", None)
                if (
                    isinstance(cand_cm, np.ndarray)
                    and cand_cm.ndim == 1
                    and cand_cm.shape[0] == kd._num_triangles
                    and cand_cm.dtype == np.int32
                    and cand_cm.flags.c_contiguous
                ):
                    if (
                        _func3d_shares_cm(pm._te_func, cand_cm)
                        and all(
                            _dist_shares_cm(sp.distribution, cand_cm, True)
                            for sp in pm._plasma.composition
                        )
                        and all(
                            _func3d_shares_cm(<Function3D> m._power_density, cand_cm)
                            for m in pm._models
                            if _is_solps_line_emitter(m)
                        )
                    ):
                        cm_obj = cand_cm

    return {
        "plasma": pm._plasma,
        "models": list(pm._models),
        "all_total_radiated_power": bool(pm._all_total_radiated_power),
        "all_supported_models": bool(all_supported),
        "has_line_models": bool(has_line_models),
        "shared_kdtree": kd,
        "kdtree_zero_outside": bool(pm._kdtree_zero_outside),
        "kdtree_piecewise_constant": bool(piecewise_const),
        "cell_map": cm_obj,
        "local_to_plasma": pm._local_to_plasma,
        "integrator": pm.integrator,
    }


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
@cython.cdivision(True)
def bake_trp_emissivity(PlasmaMaterial pm not None):
    """
    Evaluate total radiated power density (W/m^3) once per unique 2D mesh cell
    for an axisymmetric piecewise-constant TotalRadiatedPower plasma.
    """
    cdef:
        MeshKDTree2D kd
        double[:, ::1] verts_mv
        np.int32_t[:, ::1] tris_mv
        np.int32_t[::1] cell_map_mv
        np.ndarray emiss_arr
        float[::1] emiss_mv
        int nt, t, i0, i1, i2, cid
        double r, z, ne, te, ni, ni_upper, nhyd, total_pd
        bint nhyd_eval, use_cell_cache
        Function2D ne_f2d, te_f2d
        TotalRadiatedPower trp
        list models
        dict cell_emiss

    if not pm._cache_loaded:
        pm._populate_cache()

    if not pm._all_total_radiated_power or pm._shared_kdtree is None or not pm._kdtree_piecewise_constant:
        raise ValueError("PlasmaMaterial is not a piecewise-constant axisymmetric TotalRadiatedPower plasma.")

    kd = pm._shared_kdtree
    verts_mv = kd._vertices_mv
    tris_mv = kd._triangles_mv
    nt = kd._num_triangles
    ne_f2d = pm._ne_f2d
    te_f2d = pm._te_f2d
    models = pm._models

    if ne_f2d is None or te_f2d is None:
        raise ValueError("Electron density/temperature are not AxisymmetricMapper Function2D.")

    emiss_arr = np.zeros(nt, dtype=np.float32)
    emiss_mv = emiss_arr

    use_cell_cache = pm._cell_map is not None
    if use_cell_cache:
        cell_map_mv = pm._cell_map_mv
        cell_emiss = {}

    for t in range(nt):
        if use_cell_cache:
            cid = cell_map_mv[t]
            if cid >= 0 and cid in cell_emiss:
                emiss_mv[t] = <float> cell_emiss[cid]
                continue

        i0 = tris_mv[t, 0]
        i1 = tris_mv[t, 1]
        i2 = tris_mv[t, 2]
        r = (verts_mv[i0, 0] + verts_mv[i1, 0] + verts_mv[i2, 0]) * (1.0 / 3.0)
        z = (verts_mv[i0, 1] + verts_mv[i1, 1] + verts_mv[i2, 1]) * (1.0 / 3.0)

        ne = ne_f2d.evaluate(r, z)
        if ne <= 0.0:
            total_pd = 0.0
        else:
            te = te_f2d.evaluate(r, z)
            if te <= 0.0:
                total_pd = 0.0
            else:
                nhyd = 0.0
                nhyd_eval = False
                total_pd = 0.0
                for trp in models:
                    if trp._line_rad_f2d is not None:
                        ni = trp._line_rad_f2d.evaluate(r, z)
                    elif trp._line_rad_density_func is not None:
                        ni = trp._line_rad_density_func.evaluate(r, 0.0, z)
                    else:
                        ni = 0.0

                    if trp._recom_f2d is not None:
                        ni_upper = trp._recom_f2d.evaluate(r, z)
                    elif trp._recom_density_func is not None:
                        ni_upper = trp._recom_density_func.evaluate(r, 0.0, z)
                    else:
                        ni_upper = 0.0

                    total_pd += trp._power_density_with_densities_rz(
                        r, z, ne, te, ni, ni_upper, &nhyd, &nhyd_eval
                    )

        emiss_mv[t] = <float> total_pd
        if use_cell_cache and cid >= 0:
            cell_emiss[cid] = total_pd

    return emiss_arr


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
@cython.cdivision(True)
def bake_channel_emissivity(
    PlasmaMaterial pm not None,
    double min_wl,
    double max_wl,
    int bins,
    double[:, ::1] channel_weights not None,
    object cell_map=None,
    bint check_isotropy=True,
    double isotropy_tol=0.01,
):
    """
    Bake volumetric channel radiance emissivity (W m^-3 sr^-1) per 2D triangle
    for K spectral channels, where channel_weights has shape (K, bins) and
    stores the exact spectral integration weights (e.g. filter[c, j] * dlambda,
    or identity weights for per-bin tracing).

    Supports TotalRadiatedPower, ExcitationLine, RecombinationLine,
    ThermalCXLine, and Bremsstrahlung (and any mixture of them).

    Returns
    -------
    (emiss_f32[Nt, K], is_isotropic: bool, max_dir_spread: float)
    """
    cdef:
        MeshKDTree2D kd
        double[:, ::1] verts_mv
        np.int32_t[:, ::1] tris_mv
        np.int32_t[::1] cell_map_mv
        np.ndarray emiss_arr
        float[:, ::1] emiss_mv
        int nt, n_ch, t, c, j, i0, i1, i2, cid, j0, j1
        double r, z, ne, te, acc, dw, trp_scale, val
        bint use_cell_cache, has_line_models
        Function2D ne_f2d, te_f2d
        list models
        PlasmaModel model
        Spectrum spec
        Point3D pt
        Vector3D vdir
        double *spec_ptr
        dict cell_cache
        list row_vals
        np.ndarray j_starts, j_ends, trp_f32
        np.int32_t[::1] j_starts_mv, j_ends_mv
        float[::1] trp_mv

    if not pm._cache_loaded:
        pm._populate_cache()

    kd = pm._shared_kdtree
    if kd is None:
        raise ValueError("PlasmaMaterial does not have a shared MeshKDTree2D.")

    verts_mv = kd._vertices_mv
    tris_mv = kd._triangles_mv
    nt = kd._num_triangles
    n_ch = channel_weights.shape[0]
    if channel_weights.shape[1] != bins:
        raise ValueError("channel_weights.shape[1] must equal bins.")

    emiss_arr = np.zeros((nt, n_ch), dtype=np.float32)
    emiss_mv = emiss_arr

    # Ultra-fast exact path for TotalRadiatedPower-only plasmas
    if pm._all_total_radiated_power and pm._kdtree_piecewise_constant:
        trp_f32 = bake_trp_emissivity(pm)
        trp_mv = trp_f32
        dw = max_wl - min_wl
        for c in range(n_ch):
            acc = 0.0
            for j in range(bins):
                acc += channel_weights[c, j]
            trp_scale = (RECIP_4_PI / dw) * acc
            for t in range(nt):
                emiss_mv[t, c] = <float> (<double> trp_mv[t] * trp_scale)
        return emiss_arr, True, 0.0

    # General path for ExcitationLine / RecombinationLine / ThermalCXLine / Bremsstrahlung / mixed
    ne_f2d = pm._ne_f2d
    te_f2d = pm._te_f2d
    if ne_f2d is None or te_f2d is None:
        raise ValueError("Electron density/temperature are not AxisymmetricMapper Function2D.")

    # Precompute active [j0, j1) support per channel to skip zero-weight bins
    j_starts = np.zeros(n_ch, dtype=np.int32)
    j_ends = np.zeros(n_ch, dtype=np.int32)
    j_starts_mv = j_starts
    j_ends_mv = j_ends
    for c in range(n_ch):
        j0 = bins
        j1 = 0
        for j in range(bins):
            if channel_weights[c, j] != 0.0:
                if j < j0:
                    j0 = j
                if j + 1 > j1:
                    j1 = j + 1
        j_starts_mv[c] = j0
        j_ends_mv[c] = j1

    models = pm._models
    spec = Spectrum(min_wl, max_wl, bins)
    spec_ptr = &spec.samples_mv[0]
    pt = new_point3d(0.0, 0.0, 0.0)
    vdir = new_vector3d(0.0, 0.0, 1.0)

    use_cell_cache = (
        cell_map is not None
        and isinstance(cell_map, np.ndarray)
        and cell_map.shape[0] == nt
        and cell_map.dtype == np.int32
    )
    if use_cell_cache:
        cell_map_mv = cell_map
        cell_cache = {}

    for t in range(nt):
        if use_cell_cache:
            cid = cell_map_mv[t]
            if cid >= 0 and cid in cell_cache:
                row_vals = cell_cache[cid]
                for c in range(n_ch):
                    emiss_mv[t, c] = <float> (<double> row_vals[c])
                continue

        i0 = tris_mv[t, 0]
        i1 = tris_mv[t, 1]
        i2 = tris_mv[t, 2]
        r = (verts_mv[i0, 0] + verts_mv[i1, 0] + verts_mv[i2, 0]) * (1.0 / 3.0)
        z = (verts_mv[i0, 1] + verts_mv[i1, 1] + verts_mv[i2, 1]) * (1.0 / 3.0)

        ne = ne_f2d.evaluate(r, z)
        if ne <= 0.0:
            if use_cell_cache and cid >= 0:
                cell_cache[cid] = [0.0] * n_ch
            continue
        te = te_f2d.evaluate(r, z)
        if te <= 0.0:
            if use_cell_cache and cid >= 0:
                cell_cache[cid] = [0.0] * n_ch
            continue

        pt.x = r
        pt.y = 0.0
        pt.z = z
        memset(spec_ptr, 0, <size_t> bins * sizeof(double))
        for model in models:
            model.emission(pt, vdir, spec)

        if use_cell_cache and cid >= 0:
            row_vals = [0.0] * n_ch
        for c in range(n_ch):
            j0 = j_starts_mv[c]
            j1 = j_ends_mv[c]
            acc = 0.0
            for j in range(j0, j1):
                acc += spec_ptr[j] * channel_weights[c, j]
            emiss_mv[t, c] = <float> acc
            if use_cell_cache and cid >= 0:
                row_vals[c] = acc
        if use_cell_cache and cid >= 0:
            cell_cache[cid] = row_vals

    # Directional isotropy verification on brightest cells (guards narrow Doppler/Zeeman filters)
    has_line_models = any(
        type(m) in (ExcitationLine, RecombinationLine, ThermalCXLine) or _is_solps_line_emitter(m)
        for m in models
    )
    cdef double max_spread = 0.0
    cdef double d_min, d_max, spread
    cdef list probe_tris, dirs
    cdef int d_idx
    if check_isotropy and has_line_models:
        # Pick up to 4 representative bright triangles across channels
        row_energy = np.asarray(emiss_arr, dtype=np.float64).sum(axis=1)
        nz_idx = np.flatnonzero(row_energy > 0.0)
        if len(nz_idx) > 0:
            order = nz_idx[np.argsort(row_energy[nz_idx])[::-1]]
            probe_tris = [int(order[0])]
            if len(order) > 1:
                probe_tris.append(int(order[len(order) // 4]))
            if len(order) > 2:
                probe_tris.append(int(order[len(order) // 2]))
            if len(order) > 3:
                probe_tris.append(int(order[(3 * len(order)) // 4]))

            dirs = [
                new_vector3d(1.0, 0.0, 0.0),
                new_vector3d(-1.0, 0.0, 0.0),
                new_vector3d(0.0, 1.0, 0.0),
                new_vector3d(0.0, -1.0, 0.0),
                new_vector3d(0.0, 0.0, 1.0),
                new_vector3d(0.0, 0.0, -1.0),
            ]

            for t in probe_tris:
                i0 = tris_mv[t, 0]
                i1 = tris_mv[t, 1]
                i2 = tris_mv[t, 2]
                pt.x = (verts_mv[i0, 0] + verts_mv[i1, 0] + verts_mv[i2, 0]) * (1.0 / 3.0)
                pt.y = 0.0
                pt.z = (verts_mv[i0, 1] + verts_mv[i1, 1] + verts_mv[i2, 1]) * (1.0 / 3.0)

                dir_vals = np.zeros((6, n_ch), dtype=np.float64)
                for d_idx in range(6):
                    memset(spec_ptr, 0, <size_t> bins * sizeof(double))
                    vdir = <Vector3D> dirs[d_idx]
                    for model in models:
                        model.emission(pt, vdir, spec)
                    for c in range(n_ch):
                        j0 = j_starts_mv[c]
                        j1 = j_ends_mv[c]
                        acc = 0.0
                        for j in range(j0, j1):
                            acc += spec_ptr[j] * channel_weights[c, j]
                        dir_vals[d_idx, c] = acc

                for c in range(n_ch):
                    d_min = float(dir_vals[:, c].min())
                    d_max = float(dir_vals[:, c].max())
                    if d_max > 1e-30:
                        spread = (d_max - d_min) / d_max
                        if spread > max_spread:
                            max_spread = spread

    return emiss_arr, (max_spread <= isotropy_tol), float(max_spread)


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
@cython.cdivision(True)
def bake_spectral_plasma_data(
    PlasmaMaterial pm not None,
    double min_wl,
    double max_wl,
    object cell_map=None,
):
    """
    Bake compact per-triangle spectral plasma data for full high-resolution
    on-GPU Doppler/Zeeman line shaping and 32-knot continuum integration.

    Returns a dict with:
      - n_lines: int
      - line_wavelengths: float32[max(n_lines, 1)]
      - line_types: uint32[max(n_lines, 1)]  (0=GaussianLine, 1=ZeemanTriplet)
      - line_pols: uint32[max(n_lines, 1)]   (0=pi, 1=sigma, 2=no)
      - line_rad_sigma: float32[Nt, max(n_lines, 1), 2]
      - line_vel: float32[Nt, max(n_lines, 1), 4]
      - has_bfield: int (0/1)
      - tri_bfield: float32[Nt, 4]
      - has_continuum: int (0/1)
      - tri_cont: float32[Nt, 32]
    """
    cdef:
        MeshKDTree2D kd
        double[:, ::1] verts_mv
        np.int32_t[:, ::1] tris_mv
        np.int32_t[::1] cell_map_mv
        int nt, t, i0, i1, i2, cid, l_idx, n_lines, k
        double r, z, ne, te, ni, ts, pec, rad, sig, dk, pad_min, pad_max, trp_const, weighted_rate, donor_n, donor_t
        bint use_cell_cache, has_bfield = False, has_continuum = False
        float b_axisym_f = 0.0
        Function2D ne_f2d, te_f2d
        VectorFunction3D b_func = None
        Vector3D v3, b3
        Point3D pt
        Vector3D vdir
        Spectrum cont_spec = None
        Spectrum trp_spec = None
        list line_groups = []
        list line_dists = []
        list line_shapes = []
        dict line_group_map = {}
        list cont_models = []
        list trp_models = []
        list vel_axisym_flags = []
        list line_wl_list = []
        list line_type_list = []
        list line_pol_list = []
        list line_mass_list = []
        list line_alpha_list = []
        double wl_margin, rad_m, alpha_m
        double fwhm_lorentz, fwhm_gauss, fwhm_full, fwhm_ratio, fwhm_l_to_tot, l_weight, log_r, p_pow
        double SIGMA2FWHM = 2.0 * sqrt(2.0 * log(2.0))
        object grp_key, ls_extra
        int g_idx, ltype_i, pi
        ParametrisedZeemanTriplet pzt
        StarkBroadenedLine sbl
        ExcitationLine exc_m
        RecombinationLine rec_m
        ThermalCXLine cx_m
        Species sp_t, donor_sp
        DistributionFunction dist_t
        object vf, ls

    if not pm._cache_loaded:
        pm._populate_cache()

    kd = pm._shared_kdtree
    if kd is None:
        raise ValueError("PlasmaMaterial does not have a shared MeshKDTree2D.")

    verts_mv = kd._vertices_mv
    tris_mv = kd._triangles_mv
    nt = kd._num_triangles
    ne_f2d = pm._ne_f2d
    te_f2d = pm._te_f2d
    if ne_f2d is None or te_f2d is None:
        raise ValueError("Electron density/temperature are not AxisymmetricMapper Function2D.")

    # Partition models into line models vs continuum models
    for m in pm._models:
        if type(m) is ExcitationLine:
            exc_m = <ExcitationLine> m
            if exc_m._target_species is None:
                exc_m._populate_cache()
            ls = exc_m._lineshape
            sp_t = exc_m._target_species
            wl_m = exc_m._wavelength
            mass_m = exc_m._line.element.atomic_weight
        elif type(m) is RecombinationLine:
            rec_m = <RecombinationLine> m
            if rec_m._target_species is None:
                rec_m._populate_cache()
            ls = rec_m._lineshape
            sp_t = rec_m._target_species
            wl_m = rec_m._wavelength
            mass_m = rec_m._line.element.atomic_weight
        elif type(m) is ThermalCXLine:
            cx_m = <ThermalCXLine> m
            if cx_m._target_species is None:
                cx_m._populate_cache()
            ls = cx_m._lineshape
            sp_t = cx_m._target_species
            wl_m = cx_m._wavelength
            mass_m = cx_m._line.element.atomic_weight
        elif _is_solps_line_emitter(m):
            if m._lineshape is None:
                m._populate_cache()
            ls = m._lineshape
            sp_t = m._target_species
            wl_m = m._wavelength
            mass_m = m._line.element.atomic_weight
        elif type(m) is Bremsstrahlung:
            cont_models.append(m)
            has_continuum = True
            continue
        elif type(m) is TotalRadiatedPower:
            trp_models.append(m)
            has_continuum = True
            continue
        else:
            raise ValueError(f"Unsupported spectral plasma model: {type(m).__name__}")

        alpha_m = 0.0
        ls_extra = None
        if type(ls) is GaussianLine:
            ltype = 0
            lpol = 2
        elif type(ls) is ZeemanTriplet:
            ltype = 1
            pol_str = ls.polarisation
            lpol = 0 if pol_str == "pi" else (1 if pol_str == "sigma" else 2)
        elif type(ls) is ParametrisedZeemanTriplet:
            pzt = <ParametrisedZeemanTriplet> ls
            ltype = 2
            pol_str = ls.polarisation
            lpol = 0 if pol_str == "pi" else (1 if pol_str == "sigma" else 2)
            alpha_m = pzt._alpha
            ls_extra = (round(pzt._alpha, 12), round(pzt._beta, 12), round(pzt._gamma, 12))
        elif type(ls) is StarkBroadenedLine:
            sbl = <StarkBroadenedLine> ls
            ltype = 3
            pol_str = ls.polarisation
            lpol = 0 if pol_str == "pi" else (1 if pol_str == "sigma" else 2)
            ls_extra = (round(sbl._cij, 15), round(sbl._aij, 12), round(sbl._bij, 12))
        else:
            raise ValueError(f"Unsupported lineshape model for GPU spectral backend: {type(ls).__name__}")

        dist_t = sp_t.distribution
        if type(dist_t) is Maxwellian:
            vf = (<Maxwellian> dist_t)._velocity
            if isinstance(vf, VectorAxisymmetricMapper):
                v_ax = 1.0
            elif isinstance(vf, VectorConstant3D):
                v_ax = 0.0
            else:
                raise ValueError(f"Unsupported species velocity function type: {type(vf).__name__}")
        elif type(dist_t) is ZeroDistribution:
            v_ax = 0.0
        else:
            raise ValueError(f"Unsupported species distribution type: {type(dist_t).__name__}")

        # Cull spectral lines whose rest wavelength is far outside [min_wl, max_wl]
        # (extra +-30 nm margin for Stark wings; conservative +-5% / +-15 nm for Doppler/Zeeman)
        wl_margin = max(30.0 if ltype == 3 else 15.0, 0.05 * float(wl_m))
        if float(wl_m) < min_wl - wl_margin or float(wl_m) > max_wl + wl_margin:
            continue

        if ltype in (1, 2, 3):
            has_bfield = True

        # Merge co-located line models sharing identical (wl, mass, lineshape, pol, params, species dist)
        grp_key = (round(float(wl_m), 9), round(float(mass_m), 9), int(ltype), int(lpol), ls_extra, id(dist_t))
        if grp_key in line_group_map:
            g_idx = line_group_map[grp_key]
            line_groups[g_idx].append(m)
        else:
            line_group_map[grp_key] = len(line_groups)
            line_groups.append([m])
            line_dists.append(dist_t)
            line_shapes.append(ls)
            vel_axisym_flags.append(v_ax)
            line_wl_list.append(float(wl_m))
            line_type_list.append(int(ltype))
            line_pol_list.append(int(lpol))
            line_mass_list.append(float(mass_m))
            line_alpha_list.append(float(alpha_m))

    if has_bfield:
        b_func = pm._plasma.get_b_field()
        if b_func is None:
            has_bfield = False
        elif isinstance(b_func, VectorAxisymmetricMapper):
            b_axisym_f = 1.0
        elif isinstance(b_func, VectorConstant3D):
            b_axisym_f = 0.0
        else:
            raise ValueError(f"Unsupported magnetic field function type: {type(b_func).__name__}")

    n_lines = len(line_groups)
    cdef int n_lines_alloc = n_lines if n_lines > 0 else 1

    # float4 per (tri, line): (rad, sigma, fwhm_stark, lorentz_weight)
    cdef np.ndarray line_rad_sig_arr = np.zeros((nt, n_lines_alloc, 4), dtype=np.float32)
    cdef np.ndarray line_vel_arr     = np.zeros((nt, n_lines_alloc, 4), dtype=np.float32)
    cdef np.ndarray tri_bfield_arr   = np.zeros((nt, 4), dtype=np.float32)
    cdef np.ndarray tri_cont_arr     = np.zeros((nt, 32), dtype=np.float32)
    cdef np.ndarray tri_flags_arr    = np.zeros(nt, dtype=np.uint8)

    cdef float[:, :, ::1] lrs_mv = line_rad_sig_arr
    cdef float[:, :, ::1] lv_mv  = line_vel_arr
    cdef float[:, ::1] bf_mv     = tri_bfield_arr
    cdef float[:, ::1] cont_mv   = tri_cont_arr
    cdef np.uint8_t[::1] flags_mv = tri_flags_arr
    cdef np.uint8_t tflag
    cdef double b_mag2, c_max

    if len(cont_models) > 0:
        dk = (max_wl - min_wl) / 31.0
        pad_min = max(1.0, min_wl - 0.5 * dk)
        pad_max = max_wl + 0.5 * dk
        cont_spec = Spectrum(pad_min, pad_max, 32)
    if len(trp_models) > 0:
        trp_spec = Spectrum(min_wl, max_wl, 1)

    pt = new_point3d(0.0, 0.0, 0.0)
    vdir = new_vector3d(0.0, 0.0, 1.0)

    use_cell_cache = (
        cell_map is not None
        and isinstance(cell_map, np.ndarray)
        and cell_map.shape[0] == nt
        and cell_map.dtype == np.int32
    )
    cdef dict cell_tri_src = {}
    cdef int src_t
    if use_cell_cache:
        cell_map_mv = cell_map

    for t in range(nt):
        if use_cell_cache:
            cid = cell_map_mv[t]
            if cid >= 0 and cid in cell_tri_src:
                src_t = cell_tri_src[cid]
                for l_idx in range(n_lines):
                    lrs_mv[t, l_idx, 0] = lrs_mv[src_t, l_idx, 0]
                    lrs_mv[t, l_idx, 1] = lrs_mv[src_t, l_idx, 1]
                    lrs_mv[t, l_idx, 2] = lrs_mv[src_t, l_idx, 2]
                    lrs_mv[t, l_idx, 3] = lrs_mv[src_t, l_idx, 3]
                    lv_mv[t, l_idx, 0]  = lv_mv[src_t, l_idx, 0]
                    lv_mv[t, l_idx, 1]  = lv_mv[src_t, l_idx, 1]
                    lv_mv[t, l_idx, 2]  = lv_mv[src_t, l_idx, 2]
                    lv_mv[t, l_idx, 3]  = lv_mv[src_t, l_idx, 3]
                if has_bfield:
                    bf_mv[t, 0] = bf_mv[src_t, 0]
                    bf_mv[t, 1] = bf_mv[src_t, 1]
                    bf_mv[t, 2] = bf_mv[src_t, 2]
                    bf_mv[t, 3] = bf_mv[src_t, 3]
                if has_continuum:
                    for k in range(32):
                        cont_mv[t, k] = cont_mv[src_t, k]
                flags_mv[t] = flags_mv[src_t]
                continue

        i0 = tris_mv[t, 0]
        i1 = tris_mv[t, 1]
        i2 = tris_mv[t, 2]
        r = (verts_mv[i0, 0] + verts_mv[i1, 0] + verts_mv[i2, 0]) * (1.0 / 3.0)
        z = (verts_mv[i0, 1] + verts_mv[i1, 1] + verts_mv[i2, 1]) * (1.0 / 3.0)

        ne = ne_f2d.evaluate(r, z)
        if ne <= 0.0:
            if use_cell_cache and cid >= 0:
                cell_tri_src[cid] = t
            continue
        te = te_f2d.evaluate(r, z)
        if te <= 0.0:
            if use_cell_cache and cid >= 0:
                cell_tri_src[cid] = t
            continue

        pt.x = r
        pt.y = 0.0
        pt.z = z

        tflag = 0
        if has_bfield:
            b3 = b_func.evaluate(r, 0.0, z)
            bf_mv[t, 0] = <float> b3.x
            bf_mv[t, 1] = <float> b3.y
            bf_mv[t, 2] = <float> b3.z
            bf_mv[t, 3] = b_axisym_f
            b_mag2 = b3.x * b3.x + b3.y * b3.y + b3.z * b3.z
            if b_mag2 > 1e-24:
                tflag |= 4  # TRI_FLAG_HAS_NONZERO_B

        for l_idx in range(n_lines):
            rad = 0.0
            dist_t = <DistributionFunction> line_dists[l_idx]
            ni = dist_t.density(r, 0.0, z)
            for m in line_groups[l_idx]:
                rad_m = 0.0
                if _is_solps_line_emitter(m):
                    rad_m = RECIP_4_PI * (<Function3D> m._power_density).evaluate(r, 0.0, z)
                elif ni > 0.0:
                    if type(m) is ExcitationLine:
                        exc_m = <ExcitationLine> m
                        pec = exc_m._rates.evaluate(ne, te)
                        rad_m = RECIP_4_PI * pec * ne * ni
                    elif type(m) is RecombinationLine:
                        rec_m = <RecombinationLine> m
                        pec = rec_m._rates.evaluate(ne, te)
                        rad_m = RECIP_4_PI * pec * ne * ni
                    else:
                        cx_m = <ThermalCXLine> m
                        weighted_rate = 0.0
                        for donor_sp, cx_rate in cx_m._rates:
                            donor_n = donor_sp.distribution.density(r, 0.0, z)
                            if donor_n > 0.0:
                                donor_t = donor_sp.distribution.effective_temperature(r, 0.0, z)
                                weighted_rate += donor_n * cx_rate.evaluate(ne, te, donor_t)
                        rad_m = RECIP_4_PI * weighted_rate * ni
                if rad_m > 0.0:
                    rad += rad_m

            if rad > 0.0:
                ltype_i = line_type_list[l_idx]
                ts = dist_t.effective_temperature(r, 0.0, z)
                if ltype_i == 3:
                    # Exact Lomanowski (2015) Stark-Doppler pseudo-Voigt parameters baked per cell!
                    sbl = <StarkBroadenedLine> line_shapes[l_idx]
                    fwhm_lorentz = sbl._cij * (ne ** sbl._aij) / (te ** sbl._bij) if (ne > 0.0 and te > 0.0) else 0.0
                    fwhm_gauss = SIGMA2FWHM * thermal_broadening(line_wl_list[l_idx], ts, line_mass_list[l_idx]) if ts > 0.0 else 0.0
                    if fwhm_lorentz > 0.0 or fwhm_gauss > 0.0:
                        if fwhm_gauss <= fwhm_lorentz:
                            fwhm_ratio = fwhm_gauss / fwhm_lorentz
                            fwhm_full = sbl._fwhm_poly_coeff_gauss[0]
                            p_pow = fwhm_ratio
                            for pi in range(1, 7):
                                fwhm_full += sbl._fwhm_poly_coeff_gauss[pi] * p_pow
                                p_pow *= fwhm_ratio
                            fwhm_full *= fwhm_lorentz
                        else:
                            fwhm_ratio = fwhm_lorentz / fwhm_gauss
                            fwhm_full = sbl._fwhm_poly_coeff_lorentz[0]
                            p_pow = fwhm_ratio
                            for pi in range(1, 7):
                                fwhm_full += sbl._fwhm_poly_coeff_lorentz[pi] * p_pow
                                p_pow *= fwhm_ratio
                            fwhm_full *= fwhm_gauss

                        sig = fwhm_full / SIGMA2FWHM
                        fwhm_l_to_tot = fwhm_lorentz / fwhm_full
                        if fwhm_l_to_tot < 0.01:
                            l_weight = 0.0
                            fwhm_full = 0.0
                        elif fwhm_l_to_tot > 0.999:
                            l_weight = 1.0
                            sig = 0.0
                        else:
                            log_r = log(fwhm_l_to_tot)
                            l_weight = sbl._weight_poly_coeff[0]
                            p_pow = log_r
                            for pi in range(1, 6):
                                l_weight += sbl._weight_poly_coeff[pi] * p_pow
                                p_pow *= log_r
                            l_weight = exp(l_weight)

                        v3 = dist_t.bulk_velocity(r, 0.0, z)
                        lrs_mv[t, l_idx, 0] = <float> rad
                        lrs_mv[t, l_idx, 1] = <float> sig
                        lrs_mv[t, l_idx, 2] = <float> fwhm_full
                        lrs_mv[t, l_idx, 3] = <float> l_weight
                        lv_mv[t, l_idx, 0]  = <float> v3.x
                        lv_mv[t, l_idx, 1]  = <float> v3.y
                        lv_mv[t, l_idx, 2]  = <float> v3.z
                        lv_mv[t, l_idx, 3]  = <float> (<double> vel_axisym_flags[l_idx])
                        tflag |= 1  # TRI_FLAG_HAS_LINE
                        if (<double> vel_axisym_flags[l_idx]) >= 0.5 and (v3.x != 0.0 or v3.y != 0.0):
                            tflag |= 2  # TRI_FLAG_HAS_AXISYM_VEL
                elif ts > 0.0:
                    sig = thermal_broadening(line_wl_list[l_idx], ts, line_mass_list[l_idx])
                    if ltype_i == 2:
                        pzt = <ParametrisedZeemanTriplet> line_shapes[l_idx]
                        sig *= sqrt(1.0 + pzt._beta * pzt._beta * (ts ** (2.0 * pzt._gamma)))
                    v3 = dist_t.bulk_velocity(r, 0.0, z)
                    lrs_mv[t, l_idx, 0] = <float> rad
                    lrs_mv[t, l_idx, 1] = <float> sig
                    lrs_mv[t, l_idx, 2] = 0.0
                    lrs_mv[t, l_idx, 3] = 0.0
                    lv_mv[t, l_idx, 0]  = <float> v3.x
                    lv_mv[t, l_idx, 1]  = <float> v3.y
                    lv_mv[t, l_idx, 2]  = <float> v3.z
                    lv_mv[t, l_idx, 3]  = <float> (<double> vel_axisym_flags[l_idx])
                    tflag |= 1  # TRI_FLAG_HAS_LINE
                    if (<double> vel_axisym_flags[l_idx]) >= 0.5 and (v3.x != 0.0 or v3.y != 0.0):
                        tflag |= 2  # TRI_FLAG_HAS_AXISYM_VEL

        c_max = 0.0
        if len(cont_models) > 0:
            memset(&cont_spec.samples_mv[0], 0, 32 * sizeof(double))
            for m in cont_models:
                (<PlasmaModel> m).emission(pt, vdir, cont_spec)
            for k in range(32):
                cont_mv[t, k] = <float> cont_spec.samples_mv[k]
                if cont_spec.samples_mv[k] > c_max:
                    c_max = cont_spec.samples_mv[k]

        if len(trp_models) > 0:
            trp_spec.samples_mv[0] = 0.0
            for m in trp_models:
                (<PlasmaModel> m).emission(pt, vdir, trp_spec)
            trp_const = trp_spec.samples_mv[0]
            if trp_const > 0.0:
                c_max += trp_const
                for k in range(32):
                    cont_mv[t, k] += <float> trp_const

        if c_max > 0.0:
            tflag |= 8  # TRI_FLAG_HAS_CONT

        flags_mv[t] = tflag

        if use_cell_cache and cid >= 0:
            cell_tri_src[cid] = t

    return {
        "n_lines": n_lines,
        "line_wavelengths": np.array(line_wl_list if n_lines > 0 else [0.0], dtype=np.float32),
        "line_types": np.array(line_type_list if n_lines > 0 else [0], dtype=np.uint32),
        "line_pols": np.array(line_pol_list if n_lines > 0 else [2], dtype=np.uint32),
        "line_alphas": np.array(line_alpha_list if n_lines > 0 else [0.0], dtype=np.float32),
        "line_rad_sigma": line_rad_sig_arr,
        "line_vel": line_vel_arr,
        "has_bfield": 1 if has_bfield else 0,
        "tri_bfield": tri_bfield_arr,
        "has_continuum": 1 if has_continuum else 0,
        "tri_cont": tri_cont_arr,
        "tri_flags": tri_flags_arr,
    }


def extract_beam_material_info(BeamMaterial bm not None):
    """Validate a BeamMaterial and return GPU-relevant beam metadata."""
    cdef:
        Beam beam = bm._beam
        Plasma plasma = bm._plasma
        list models = list(bm._models)
        object att = beam._attenuator
        object integ = bm.integrator
        bint all_supported = True
        object m, ls

    if beam is None or plasma is None or att is None or not models:
        return {
            "all_supported": False,
            "reason": "BeamMaterial is missing beam, plasma, attenuator, or models.",
        }

    if not isinstance(integ, NumericalIntegrator):
        return {
            "all_supported": False,
            "reason": f"Unsupported beam integrator: {type(integ).__name__}.",
        }

    for m in models:
        if getattr(m, "__dict__", None) is not None and "emission" in m.__dict__:
            return {
                "all_supported": False,
                "reason": f"Custom Python emission override on {type(m).__name__} is not supported on GPU.",
            }
        if type(m) is BeamCXLine:
            if (<BeamCXLine> m)._target_species is None:
                (<BeamCXLine> m)._populate_cache()
            ls = (<BeamCXLine> m)._lineshape
            if type(ls) not in (GaussianLine, ZeemanTriplet, ParametrisedZeemanTriplet, StarkBroadenedLine):
                return {
                    "all_supported": False,
                    "reason": f"Unsupported BeamCXLine lineshape for GPU: {type(ls).__name__}.",
                }
        elif type(m) is BeamEmissionLine:
            if (<BeamEmissionLine> m)._rates_list is None:
                (<BeamEmissionLine> m)._populate_cache()
            ls = (<BeamEmissionLine> m)._lineshape
            if type(ls) is not BeamEmissionMultiplet:
                return {
                    "all_supported": False,
                    "reason": f"Unsupported BeamEmissionLine lineshape for GPU: {type(ls).__name__}.",
                }
        else:
            return {
                "all_supported": False,
                "reason": f"Unsupported BeamModel for GPU: {type(m).__name__}.",
            }

    return {
        "all_supported": True,
        "beam": beam,
        "plasma": plasma,
        "models": models,
        "integrator": integ,
        "is_single_ray_attenuator": (type(att) is SingleRayAttenuator),
    }


def beam_state_key(BeamMaterial bm not None):
    """Return a lightweight hashable fingerprint of a BeamMaterial's current state."""
    cdef:
        Beam beam = bm._beam
        Plasma plasma = bm._plasma
        object att = beam._attenuator
        NumericalIntegrator integ = <NumericalIntegrator> bm.integrator
        AffineMatrix3D b_tf = beam.to_root()
        AffineMatrix3D p_tf = plasma.to_root()
        bint att_ready = True
        double clamp_sig = 5.0
        bint clamp_zero = False
        double att_step = 0.0

    if type(att) is SingleRayAttenuator:
        att_ready = (<SingleRayAttenuator> att)._density is not None
        clamp_sig = sqrt((<SingleRayAttenuator> att)._clamp_sigma_sqr)
        clamp_zero = bool((<SingleRayAttenuator> att).clamp_to_zero)
        att_step = (<SingleRayAttenuator> att)._step

    return (
        beam._energy,
        beam._power,
        beam._temperature,
        beam._sigma,
        beam._divergence_x,
        beam._divergence_y,
        beam._length,
        integ._step,
        integ._min_samples,
        clamp_sig,
        clamp_zero,
        att_step,
        att_ready,
        len(bm._models),
        (
            b_tf[0, 0], b_tf[0, 1], b_tf[0, 2], b_tf[0, 3],
            b_tf[1, 0], b_tf[1, 1], b_tf[1, 2], b_tf[1, 3],
            b_tf[2, 0], b_tf[2, 1], b_tf[2, 2], b_tf[2, 3],
        ),
        (
            p_tf[0, 0], p_tf[0, 1], p_tf[0, 2], p_tf[0, 3],
            p_tf[1, 0], p_tf[1, 1], p_tf[1, 2], p_tf[1, 3],
            p_tf[2, 0], p_tf[2, 1], p_tf[2, 2], p_tf[2, 3],
        ),
    )


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
@cython.cdivision(True)
def bake_spectral_beams_data(
    list beam_materials not None,
    double min_wl,
    double max_wl,
):
    """
    Bake one or more 3D BeamMaterial volumes (BeamCXLine & BeamEmissionLine / MSE)
    into a single packed float4-aligned GPU buffer ``beam_blob``.

    For SingleRayAttenuator beams, the steep transverse Gaussian and 1D axial
    attenuation are evaluated analytically / via 1D LUT on GPU while the 3D
    frustum-aligned grid stores only the smoothly varying plasma-weighted
    coefficients, linewidths, velocities, and B-field.
    """
    cdef:
        double RECIP_E = 1.0 / ELEMENTARY_CHARGE
        double RECIP_AMU = 1.0 / ATOMIC_MASS
        double SIGMA2FWHM = 2.0 * sqrt(2.0 * log(2.0))
        list baked_beams = []
        BeamMaterial bm
        Beam beam
        Plasma plasma
        NumericalIntegrator integ
        SingleRayAttenuator sra
        BeamCXLine cx_m
        BeamEmissionLine bes_m
        BeamEmissionMultiplet bes_ls
        ParametrisedZeemanTriplet pzt
        StarkBroadenedLine sbl
        BeamCXPEC cx_rate
        DistributionFunction dist_t
        VectorFunction3D b_func
        AffineMatrix3D w2b, b2p, w2p
        Point3D pt_b, pt_p
        Vector3D bdir_b, bdir_p, donor_vel, recv_vel, inter_vel, b3
        double beam_len, sigma0, tanx, tany, speed_ms, clamp_sig, r_max
        double wl_m, mass_m, alpha_m, wl_margin, max_shift
        double bx, by, bz, sx, sy, px, py, pz, u_val, v_val, w_val
        double ne, te, ion_d, zeff, b_mag, b_mag2, max_b_mag2
        double recv_d, recv_t, inter_spd, inter_e, rate, total_pop, pop_val, rad_c, sig
        double fwhm_lorentz, fwhm_gauss, fwhm_full, fwhm_ratio, fwhm_l_to_tot, l_weight, log_r, p_pow
        double s2p, d_inv, frac_sig, frac_pi, s1_s0, i_s0, w_s1, p2_p3, p4_p3, i_p3, w_pi2, w_pi3, w_pi4
        double b_dens, z_val, step_sz
        int nx, ny, nz, n_atten, n_vox, ix, iy, iz, vidx, l_idx, n_lines, pi, k
        int ltype, lpol, m_state, dx_i, dy_i, dz_i, nx_i, ny_i, nz_i, nidx, n_cnt
        bint is_sra, clamp_zero, need_bfield, const_slot1, any_valid_slice, has_cx_lines, zeff_computed
        np.ndarray atten_arr, bfield_arr, slot0_arr, slot1_arr
        float[::1] atten_mv
        float[:, ::1] bf_mv, s0_mv, s1_mv
        np.ndarray s0_copy
        float[:, ::1] s0_copy_mv
        float s_acc, f_acc, lw_acc
        list active_lines, slot0_list, slot1_list, slot1_const_flags, slot1_dedup_keys
        dict pop_cache, line_entry

    for bm in beam_materials:
        beam = bm._beam
        plasma = bm._plasma
        integ = <NumericalIntegrator> bm.integrator

        is_sra = (type(beam._attenuator) is SingleRayAttenuator)
        if is_sra:
            sra = <SingleRayAttenuator> beam._attenuator
            if sra._stopping_data is None or sra._density is None:
                sra.calculate_attenuation()
            clamp_sig = sqrt(sra._clamp_sigma_sqr)
            clamp_zero = bool(sra.clamp_to_zero)
        else:
            sra = None
            clamp_sig = float(getattr(beam._attenuator, "clamp_sigma", 5.0))
            clamp_zero = False

        beam_len = beam._length
        sigma0 = beam._sigma
        tanx = beam._tanxdiv
        tany = beam._tanydiv
        speed_ms = sqrt(2.0 * beam._energy * ELEMENTARY_CHARGE * RECIP_AMU)
        step_sz = integ._step

        # Filter and prepare active lines in wavelength window
        active_lines = []
        need_bfield = False
        for m in bm._models:
            if type(m) is BeamCXLine:
                cx_m = <BeamCXLine> m
                if cx_m._target_species is None:
                    cx_m._populate_cache()
                wl_m = cx_m._wavelength
                mass_m = cx_m._line.element.atomic_weight
                ls = cx_m._lineshape
                alpha_m = 0.0
                if type(ls) is GaussianLine:
                    ltype = 0
                    lpol = 2
                elif type(ls) is ZeemanTriplet:
                    ltype = 1
                    pol_str = ls.polarisation
                    lpol = 0 if pol_str == "pi" else (1 if pol_str == "sigma" else 2)
                elif type(ls) is ParametrisedZeemanTriplet:
                    pzt = <ParametrisedZeemanTriplet> ls
                    ltype = 2
                    pol_str = ls.polarisation
                    lpol = 0 if pol_str == "pi" else (1 if pol_str == "sigma" else 2)
                    alpha_m = pzt._alpha
                elif type(ls) is StarkBroadenedLine:
                    ltype = 3
                    pol_str = ls.polarisation
                    lpol = 0 if pol_str == "pi" else (1 if pol_str == "sigma" else 2)
                else:
                    raise ValueError(f"Unsupported BeamCXLine lineshape: {type(ls).__name__}")

                wl_margin = max(30.0 if ltype == 3 else 15.0, 0.05 * wl_m)
                if wl_m < min_wl - wl_margin or wl_m > max_wl + wl_margin:
                    continue

                if ltype in (1, 2, 3):
                    need_bfield = True

                dist_t = cx_m._target_species.distribution
                const_slot1 = (
                    type(dist_t) is ZeroDistribution
                    or (type(dist_t) is Maxwellian and isinstance((<Maxwellian> dist_t)._velocity, VectorConstant3D))
                )
                active_lines.append({
                    "model": cx_m,
                    "is_bes": False,
                    "wavelength": wl_m,
                    "mass": mass_m,
                    "ltype": ltype,
                    "lpol": lpol,
                    "alpha": alpha_m,
                    "lineshape": ls,
                    "dist": dist_t,
                    "const_slot1": const_slot1,
                })

            elif type(m) is BeamEmissionLine:
                bes_m = <BeamEmissionLine> m
                if bes_m._rates_list is None:
                    bes_m._populate_cache()
                wl_m = bes_m._wavelength
                bes_ls = <BeamEmissionMultiplet> bes_m._lineshape
                max_shift = wl_m * (speed_ms / SPEED_OF_LIGHT) + 15.0
                if wl_m < min_wl - max_shift or wl_m > max_wl + max_shift:
                    continue

                need_bfield = True
                const_slot1 = (
                    type(bes_ls._sigma_to_pi).__name__ == "Constant2D"
                    and type(bes_ls._sigma1_to_sigma0).__name__ == "Constant1D"
                    and type(bes_ls._pi2_to_pi3).__name__ == "Constant1D"
                    and type(bes_ls._pi4_to_pi3).__name__ == "Constant1D"
                )
                active_lines.append({
                    "model": bes_m,
                    "is_bes": True,
                    "wavelength": wl_m,
                    "mass": beam._element.atomic_weight,
                    "ltype": 4,
                    "lpol": 2,
                    "alpha": 0.0,
                    "lineshape": bes_ls,
                    "dist": None,
                    "const_slot1": const_slot1,
                })
            else:
                raise ValueError(f"Unsupported BeamModel: {type(m).__name__}")

        n_lines = len(active_lines)
        if n_lines == 0:
            continue
        has_cx_lines = any(not le["is_bes"] for le in active_lines)

        # Choose frustum grid resolution (nx, ny, nz) — always odd transverse dims so u=v=0 hits beam axis
        r_max = clamp_sig * sqrt(sigma0 * sigma0 + (beam_len * max(tanx, tany)) ** 2)
        if is_sra:
            nx = 7 if r_max <= 0.35 else (9 if r_max <= 0.70 else 11)
        else:
            nx = 15
        ny = nx
        nz = min(129, max(49, int(ceil(beam_len / 0.03)) + 1))
        n_vox = nx * ny * nz

        # Sample 1D axial attenuation LUT for SingleRayAttenuator
        if is_sra:
            n_atten = 257
            atten_arr = np.zeros(n_atten, dtype=np.float32)
            atten_mv = atten_arr
            for k in range(n_atten):
                z_val = beam_len * (<double> k) / (<double> (n_atten - 1))
                atten_mv[k] = <float> max(0.0, sra._density.evaluate(z_val))
        else:
            n_atten = 1
            atten_arr = np.ones(1, dtype=np.float32)

        w2b = beam.to_local()
        b2p = beam.to(plasma)
        w2p = plasma.to_local()
        b_func = plasma.get_b_field()

        bfield_arr = np.zeros((n_vox, 4), dtype=np.float32)
        bf_mv = bfield_arr

        slot0_list = []
        slot1_list = []
        slot1_const_flags = []
        slot1_dedup_keys = []
        for l_idx in range(n_lines):
            line_entry = active_lines[l_idx]
            slot0_list.append(np.zeros((n_vox, 4), dtype=np.float32))
            if line_entry["const_slot1"]:
                slot1_list.append(np.zeros((1, 4), dtype=np.float32))
                slot1_const_flags.append(1)
            else:
                slot1_list.append(np.zeros((n_vox, 4), dtype=np.float32))
                slot1_const_flags.append(0)
            if not line_entry["is_bes"]:
                slot1_dedup_keys.append(("cx", id(line_entry["dist"]), slot1_const_flags[l_idx]))
            else:
                slot1_dedup_keys.append(("bes", l_idx, slot1_const_flags[l_idx]))

        # Fill spatially constant slot1 entries once
        for l_idx in range(n_lines):
            if slot1_const_flags[l_idx]:
                line_entry = active_lines[l_idx]
                s1_mv = slot1_list[l_idx]
                if not line_entry["is_bes"]:
                    dist_t = <DistributionFunction> line_entry["dist"]
                    recv_vel = dist_t.bulk_velocity(0.0, 0.0, 0.0)
                    s1_mv[0, 0] = <float> recv_vel.x
                    s1_mv[0, 1] = <float> recv_vel.y
                    s1_mv[0, 2] = <float> recv_vel.z
                    s1_mv[0, 3] = 0.0
                else:
                    bes_ls = <BeamEmissionMultiplet> line_entry["lineshape"]
                    s2p = bes_ls._sigma_to_pi.evaluate(1e19, beam._energy)
                    d_inv = 1.0 / (1.0 + s2p)
                    frac_sig = s2p * d_inv
                    frac_pi = 0.5 * d_inv
                    s1_s0 = bes_ls._sigma1_to_sigma0.evaluate(1e19)
                    i_s0 = 1.0 / (s1_s0 + 1.0)
                    w_s1 = frac_sig * (0.5 * s1_s0 * i_s0)
                    p2_p3 = bes_ls._pi2_to_pi3.evaluate(1e19)
                    p4_p3 = bes_ls._pi4_to_pi3.evaluate(1e19)
                    i_p3 = 1.0 / (1.0 + p2_p3 + p4_p3)
                    w_pi2 = frac_pi * (p2_p3 * i_p3)
                    w_pi3 = frac_pi * i_p3
                    w_pi4 = frac_pi * (p4_p3 * i_p3)
                    s1_mv[0, 0] = <float> w_s1
                    s1_mv[0, 1] = <float> w_pi2
                    s1_mv[0, 2] = <float> w_pi3
                    s1_mv[0, 3] = <float> w_pi4

        # Bake 3D frustum grid (u, v in [-1, 1], w in [0, 1])
        max_b_mag2 = 0.0
        pt_b = new_point3d(0.0, 0.0, 0.0)
        for iz in range(nz):
            w_val = (<double> iz) / (<double> (nz - 1))
            bz = w_val * beam_len
            if is_sra and sra._density.evaluate(bz) <= 0.0:
                continue
            sx = sqrt(sigma0 * sigma0 + (bz * tanx) * (bz * tanx))
            sy = sqrt(sigma0 * sigma0 + (bz * tany) * (bz * tany))

            for iy in range(ny):
                v_val = -1.0 + 2.0 * (<double> iy) / (<double> (ny - 1))
                by = v_val * clamp_sig * sy
                for ix in range(nx):
                    u_val = -1.0 + 2.0 * (<double> ix) / (<double> (nx - 1))
                    bx = u_val * clamp_sig * sx
                    vidx = (iz * ny + iy) * nx + ix

                    if not is_sra:
                        b_dens = beam.density(bx, by, bz)
                        if b_dens <= 0.0:
                            continue
                    else:
                        b_dens = 1.0

                    pt_b.x = bx
                    pt_b.y = by
                    pt_b.z = bz
                    pt_p = pt_b.transform(b2p)
                    px = pt_p.x
                    py = pt_p.y
                    pz = pt_p.z

                    # Evaluate B-field once per voxel
                    if b_func is not None:
                        b3 = b_func.evaluate(px, py, pz)
                        b_mag2 = b3.x * b3.x + b3.y * b3.y + b3.z * b3.z
                        b_mag = sqrt(b_mag2)
                        if b_mag2 > max_b_mag2:
                            max_b_mag2 = b_mag2
                        bf_mv[vidx, 0] = <float> b3.x
                        bf_mv[vidx, 1] = <float> b3.y
                        bf_mv[vidx, 2] = <float> b3.z
                        bf_mv[vidx, 3] = 0.0
                    else:
                        b_mag = 0.0

                    # Beam velocity in plasma space (including exact divergence at bx, by, bz)
                    bdir_b = beam.direction(bx, by, bz)
                    bdir_p = bdir_b.transform(b2p).normalise()
                    donor_vel = bdir_p.mul(speed_ms)

                    ne = plasma._electron_distribution.density(px, py, pz)
                    te = plasma._electron_distribution.effective_temperature(px, py, pz)
                    ion_d = 0.0
                    zeff = 0.0
                    zeff_computed = False
                    pop_cache = {}

                    for l_idx in range(n_lines):
                        line_entry = active_lines[l_idx]
                        s0_mv = slot0_list[l_idx]

                        if not line_entry["is_bes"]:
                            cx_m = <BeamCXLine> line_entry["model"]
                            dist_t = <DistributionFunction> line_entry["dist"]

                            if not slot1_const_flags[l_idx]:
                                recv_vel = dist_t.bulk_velocity(px, py, pz)
                                s1_mv = slot1_list[l_idx]
                                s1_mv[vidx, 0] = <float> recv_vel.x
                                s1_mv[vidx, 1] = <float> recv_vel.y
                                s1_mv[vidx, 2] = <float> recv_vel.z
                                s1_mv[vidx, 3] = 0.0
                            else:
                                recv_vel = dist_t.bulk_velocity(px, py, pz)

                            recv_d = dist_t.density(px, py, pz)
                            if recv_d <= 0.0:
                                continue
                            recv_t = dist_t.effective_temperature(px, py, pz)
                            if recv_t <= 0.0:
                                continue

                            if not zeff_computed:
                                ion_d = plasma.ion_density(px, py, pz)
                                zeff = plasma.z_effective(px, py, pz)
                                zeff_computed = True

                            inter_vel = donor_vel.sub(recv_vel)
                            inter_spd = inter_vel.get_length()
                            inter_e = 0.5 * inter_spd * inter_spd * RECIP_E * ATOMIC_MASS

                            # Population-weighted CX rate with metastable population cache across lines!
                            rate = cx_m._ground_beam_rate.evaluate(inter_e, recv_t, ion_d, zeff, b_mag)
                            total_pop = 1.0
                            for cx_rate, pop_data in cx_m._excited_beam_data:
                                m_state = cx_rate.donor_metastable
                                if m_state in pop_cache:
                                    pop_val = <double> pop_cache[m_state]
                                else:
                                    pop_val = cx_m._beam_population(px, py, pz, donor_vel, pop_data)
                                    pop_cache[m_state] = pop_val
                                rate += pop_val * cx_rate.evaluate(inter_e, recv_t, ion_d, zeff, b_mag)
                                total_pop += pop_val
                            rate /= total_pop

                            rad_c = RECIP_4_PI * b_dens * recv_d * rate
                            if rad_c <= 0.0:
                                continue

                            ltype = line_entry["ltype"]
                            wl_m = line_entry["wavelength"]
                            mass_m = line_entry["mass"]
                            if ltype == 3:
                                sbl = <StarkBroadenedLine> line_entry["lineshape"]
                                fwhm_lorentz = sbl._cij * (ne ** sbl._aij) / (te ** sbl._bij) if (ne > 0.0 and te > 0.0) else 0.0
                                fwhm_gauss = SIGMA2FWHM * thermal_broadening(wl_m, recv_t, mass_m)
                                if fwhm_lorentz > 0.0 or fwhm_gauss > 0.0:
                                    if fwhm_gauss <= fwhm_lorentz:
                                        fwhm_ratio = fwhm_gauss / fwhm_lorentz
                                        fwhm_full = sbl._fwhm_poly_coeff_gauss[0]
                                        p_pow = fwhm_ratio
                                        for pi in range(1, 7):
                                            fwhm_full += sbl._fwhm_poly_coeff_gauss[pi] * p_pow
                                            p_pow *= fwhm_ratio
                                        fwhm_full *= fwhm_lorentz
                                    else:
                                        fwhm_ratio = fwhm_lorentz / fwhm_gauss
                                        fwhm_full = sbl._fwhm_poly_coeff_lorentz[0]
                                        p_pow = fwhm_ratio
                                        for pi in range(1, 7):
                                            fwhm_full += sbl._fwhm_poly_coeff_lorentz[pi] * p_pow
                                            p_pow *= fwhm_ratio
                                        fwhm_full *= fwhm_gauss

                                    sig = fwhm_full / SIGMA2FWHM
                                    fwhm_l_to_tot = fwhm_lorentz / fwhm_full
                                    if fwhm_l_to_tot < 0.01:
                                        l_weight = 0.0
                                        fwhm_full = 0.0
                                    elif fwhm_l_to_tot > 0.999:
                                        l_weight = 1.0
                                        sig = 0.0
                                    else:
                                        log_r = log(fwhm_l_to_tot)
                                        l_weight = sbl._weight_poly_coeff[0]
                                        p_pow = log_r
                                        for pi in range(1, 6):
                                            l_weight += sbl._weight_poly_coeff[pi] * p_pow
                                            p_pow *= log_r
                                        l_weight = exp(l_weight)

                                    s0_mv[vidx, 0] = <float> rad_c
                                    s0_mv[vidx, 1] = <float> sig
                                    s0_mv[vidx, 2] = <float> fwhm_full
                                    s0_mv[vidx, 3] = <float> l_weight
                            else:
                                sig = thermal_broadening(wl_m, recv_t, mass_m)
                                if ltype == 2:
                                    pzt = <ParametrisedZeemanTriplet> line_entry["lineshape"]
                                    sig *= sqrt(1.0 + pzt._beta * pzt._beta * (recv_t ** (2.0 * pzt._gamma)))
                                s0_mv[vidx, 0] = <float> rad_c
                                s0_mv[vidx, 1] = <float> sig
                                s0_mv[vidx, 2] = 0.0
                                s0_mv[vidx, 3] = 0.0
                        else:
                            # BeamEmissionLine (BES / Motional Stark Effect)
                            if ne <= 0.0 or te <= 0.0:
                                continue
                            bes_m = <BeamEmissionLine> line_entry["model"]
                            bes_ls = <BeamEmissionMultiplet> line_entry["lineshape"]
                            rate = bes_m._beam_emission_rate(px, py, pz, donor_vel)
                            rad_c = RECIP_4_PI * b_dens * rate
                            if rad_c <= 0.0:
                                continue
                            sig = thermal_broadening(
                                line_entry["wavelength"],
                                beam._temperature,
                                line_entry["mass"],
                            ) if beam._temperature > 0.0 else 0.0
                            s0_mv[vidx, 0] = <float> rad_c
                            s0_mv[vidx, 1] = <float> sig
                            s0_mv[vidx, 2] = 0.0
                            s0_mv[vidx, 3] = 0.0

                            if not slot1_const_flags[l_idx]:
                                s2p = bes_ls._sigma_to_pi.evaluate(ne, beam._energy)
                                d_inv = 1.0 / (1.0 + s2p)
                                frac_sig = s2p * d_inv
                                frac_pi = 0.5 * d_inv
                                s1_s0 = bes_ls._sigma1_to_sigma0.evaluate(ne)
                                i_s0 = 1.0 / (s1_s0 + 1.0)
                                w_s1 = frac_sig * (0.5 * s1_s0 * i_s0)
                                p2_p3 = bes_ls._pi2_to_pi3.evaluate(ne)
                                p4_p3 = bes_ls._pi4_to_pi3.evaluate(ne)
                                i_p3 = 1.0 / (1.0 + p2_p3 + p4_p3)
                                w_pi2 = frac_pi * (p2_p3 * i_p3)
                                w_pi3 = frac_pi * i_p3
                                w_pi4 = frac_pi * (p4_p3 * i_p3)
                                s1_mv = slot1_list[l_idx]
                                s1_mv[vidx, 0] = <float> w_s1
                                s1_mv[vidx, 1] = <float> w_pi2
                                s1_mv[vidx, 2] = <float> w_pi3
                                s1_mv[vidx, 3] = <float> w_pi4

        # Preserve accurate linewidths across sharp plasma boundaries during trilinear interpolation
        for l_idx in range(n_lines):
            slot0_arr = slot0_list[l_idx]
            s0_copy = slot0_arr.copy()
            s0_mv = slot0_arr
            s0_copy_mv = s0_copy
            for iz in range(nz):
                for iy in range(ny):
                    for ix in range(nx):
                        vidx = (iz * ny + iy) * nx + ix
                        if s0_copy_mv[vidx, 0] == 0.0 and s0_copy_mv[vidx, 1] == 0.0 and s0_copy_mv[vidx, 2] == 0.0:
                            s_acc = 0.0
                            f_acc = 0.0
                            lw_acc = 0.0
                            n_cnt = 0
                            for dz_i in (-1, 0, 1):
                                nz_i = iz + dz_i
                                if nz_i < 0 or nz_i >= nz:
                                    continue
                                for dy_i in (-1, 0, 1):
                                    ny_i = iy + dy_i
                                    if ny_i < 0 or ny_i >= ny:
                                        continue
                                    for dx_i in (-1, 0, 1):
                                        if dx_i == 0 and dy_i == 0 and dz_i == 0:
                                            continue
                                        nx_i = ix + dx_i
                                        if nx_i < 0 or nx_i >= nx:
                                            continue
                                        nidx = (nz_i * ny + ny_i) * nx + nx_i
                                        if s0_copy_mv[nidx, 1] > 0.0 or s0_copy_mv[nidx, 2] > 0.0:
                                            s_acc += s0_copy_mv[nidx, 1]
                                            f_acc += s0_copy_mv[nidx, 2]
                                            lw_acc += s0_copy_mv[nidx, 3]
                                            n_cnt += 1
                            if n_cnt > 0:
                                s0_mv[vidx, 1] = s_acc / (<float> n_cnt)
                                s0_mv[vidx, 2] = f_acc / (<float> n_cnt)
                                s0_mv[vidx, 3] = lw_acc / (<float> n_cnt)

        has_nonzero_b = need_bfield and (max_b_mag2 > 1e-24)
        baked_beams.append({
            "w2b": w2b,
            "b2p": b2p,
            "w2p": w2p,
            "sigma0": sigma0,
            "tanx": tanx,
            "tany": tany,
            "length": beam_len,
            "clamp_sig": clamp_sig,
            "step_sz": step_sz,
            "min_samples": integ._min_samples,
            "speed_ms": speed_ms,
            "nx": nx,
            "ny": ny,
            "nz": nz,
            "is_sra": is_sra,
            "clamp_zero": clamp_zero,
            "has_bfield": has_nonzero_b,
            "atten_arr": atten_arr,
            "n_atten": n_atten,
            "bfield_arr": bfield_arr if has_nonzero_b else None,
            "active_lines": active_lines,
            "slot0_list": slot0_list,
            "slot1_list": slot1_list,
            "slot1_const_flags": slot1_const_flags,
            "slot1_dedup_keys": slot1_dedup_keys,
        })

    cdef int n_beams = len(baked_beams)
    if n_beams == 0:
        return {
            "n_beams": 0,
            "beam_blob": np.zeros((1, 4), dtype=np.float32),
        }

    # First pass: compute exact float4 offsets for every section in beam_blob
    cdef int cursor_f4 = n_beams * 10  # BeamMeta[n_beams], 10 float4s each
    cdef list beam_layouts = []
    cdef int lm_off, w2p_off, att_off, att_f4, bf_off, s0_off, s1_off
    cdef dict dedup_s1_map
    cdef object dkey

    for binfo in baked_beams:
        n_lines = len(binfo["active_lines"])
        n_vox = binfo["nx"] * binfo["ny"] * binfo["nz"]

        lm_off = cursor_f4
        cursor_f4 += n_lines * 2  # BeamLineMeta: 2 float4s per line

        w2p_off = cursor_f4
        cursor_f4 += 3  # 3 float4 rows of world_to_plasma linear rotation

        att_off = cursor_f4
        att_f4 = (binfo["n_atten"] + 3) // 4
        cursor_f4 += att_f4

        if binfo["has_bfield"]:
            bf_off = cursor_f4
            cursor_f4 += n_vox
        else:
            bf_off = 0

        s0_offs = []
        s1_offs = []
        dedup_s1_map = {}
        for l_idx in range(n_lines):
            s0_off = cursor_f4
            cursor_f4 += n_vox
            s0_offs.append(s0_off)

            dkey = binfo["slot1_dedup_keys"][l_idx]
            if dkey in dedup_s1_map:
                s1_offs.append(dedup_s1_map[dkey])
            else:
                s1_off = cursor_f4
                cursor_f4 += 1 if binfo["slot1_const_flags"][l_idx] else n_vox
                dedup_s1_map[dkey] = s1_off
                s1_offs.append(s1_off)

        beam_layouts.append({
            "lm_off": lm_off,
            "w2p_off": w2p_off,
            "att_off": att_off,
            "att_f4": att_f4,
            "bf_off": bf_off,
            "s0_offs": s0_offs,
            "s1_offs": s1_offs,
        })

    # Second pass: pack beam_blob (uint32 + float32 view on identical memory)
    blob_u32 = np.zeros((cursor_f4, 4), dtype=np.uint32)
    blob_f32 = blob_u32.view(np.float32)

    cdef int b_idx, hdr_off, lm_i, b_flags, n_att
    for b_idx, (binfo, lay) in enumerate(zip(baked_beams, beam_layouts)):
        hdr_off = b_idx * 10
        w2b = binfo["w2b"]
        b2p = binfo["b2p"]
        w2p = binfo["w2p"]

        # w2b_row0..2
        blob_f32[hdr_off + 0] = (w2b[0, 0], w2b[0, 1], w2b[0, 2], w2b[0, 3])
        blob_f32[hdr_off + 1] = (w2b[1, 0], w2b[1, 1], w2b[1, 2], w2b[1, 3])
        blob_f32[hdr_off + 2] = (w2b[2, 0], w2b[2, 1], w2b[2, 2], w2b[2, 3])
        # b2p_rot0..2 + (sigma0, tanx, tany)
        blob_f32[hdr_off + 3] = (b2p[0, 0], b2p[0, 1], b2p[0, 2], binfo["sigma0"])
        blob_f32[hdr_off + 4] = (b2p[1, 0], b2p[1, 1], b2p[1, 2], binfo["tanx"])
        blob_f32[hdr_off + 5] = (b2p[2, 0], b2p[2, 1], b2p[2, 2], binfo["tany"])
        # geom_params
        blob_f32[hdr_off + 6] = (binfo["length"], binfo["clamp_sig"], binfo["step_sz"], binfo["speed_ms"])
        # dims
        b_flags = (1 if binfo["is_sra"] else 0) | (2 if binfo["clamp_zero"] else 0) | (4 if binfo["has_bfield"] else 0)
        blob_u32[hdr_off + 7] = (binfo["nx"], binfo["ny"], binfo["nz"], b_flags)
        # offsets_a
        n_lines = len(binfo["active_lines"])
        blob_u32[hdr_off + 8] = (lay["lm_off"], lay["att_off"], lay["bf_off"], n_lines)
        # offsets_b
        blob_u32[hdr_off + 9] = (binfo["n_atten"], binfo["min_samples"], lay["w2p_off"], 0)

        # w2p linear rotation rows
        w2p_off = lay["w2p_off"]
        blob_f32[w2p_off + 0] = (w2p[0, 0], w2p[0, 1], w2p[0, 2], 0.0)
        blob_f32[w2p_off + 1] = (w2p[1, 0], w2p[1, 1], w2p[1, 2], 0.0)
        blob_f32[w2p_off + 2] = (w2p[2, 0], w2p[2, 1], w2p[2, 2], 0.0)

        # 1D attenuation LUT
        att_off = lay["att_off"]
        n_att = binfo["n_atten"]
        blob_f32[att_off : att_off + lay["att_f4"]].ravel()[:n_att] = binfo["atten_arr"]

        # 3D B-field grid
        n_vox = binfo["nx"] * binfo["ny"] * binfo["nz"]
        if binfo["has_bfield"]:
            bf_off = lay["bf_off"]
            blob_f32[bf_off : bf_off + n_vox] = binfo["bfield_arr"]

        # BeamLineMeta + per-line slot0 & slot1
        written_s1 = set()
        for l_idx, line_entry in enumerate(binfo["active_lines"]):
            lm_i = lay["lm_off"] + l_idx * 2
            blob_f32[lm_i, 0] = <float> line_entry["wavelength"]
            blob_u32[lm_i, 1] = <uint32_t> line_entry["ltype"]
            blob_u32[lm_i, 2] = <uint32_t> line_entry["lpol"]
            blob_f32[lm_i, 3] = <float> line_entry["alpha"]

            s0_off = lay["s0_offs"][l_idx]
            s1_off = lay["s1_offs"][l_idx]
            blob_u32[lm_i + 1, 0] = <uint32_t> s0_off
            blob_u32[lm_i + 1, 1] = <uint32_t> s1_off
            blob_u32[lm_i + 1, 2] = <uint32_t> (1 if binfo["slot1_const_flags"][l_idx] else 0)
            blob_u32[lm_i + 1, 3] = 0

            blob_f32[s0_off : s0_off + n_vox] = binfo["slot0_list"][l_idx]
            if s1_off not in written_s1:
                s1_len = 1 if binfo["slot1_const_flags"][l_idx] else n_vox
                blob_f32[s1_off : s1_off + s1_len] = binfo["slot1_list"][l_idx]
                written_s1.add(s1_off)

    return {
        "n_beams": n_beams,
        "beam_blob": np.ascontiguousarray(blob_f32, dtype=np.float32),
    }


def extract_power_pipeline_filter(PowerPipeline2D pipeline not None, int slice_id):
    """Return contiguous float64 spectral filter weights for a 2D Power/Radiance pipeline slice."""
    return np.ascontiguousarray(pipeline._resampled_filter[slice_id], dtype=np.float64)


def extract_power_pipeline0d_filter(PowerPipeline0D pipeline not None, int slice_id):
    """Return contiguous float64 spectral filter weights for a 0D Power/Radiance pipeline slice."""
    return np.ascontiguousarray(pipeline._resampled_filter[slice_id], dtype=np.float64)


def update_power_pipeline_0d(PowerPipeline0D pipeline not None, int slice_id, double mean, double variance, int samples):
    """Update a 0D PowerPipeline0D / RadiancePipeline0D with combined sample statistics."""
    pipeline.update(slice_id, (mean, variance), samples)


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
def bulk_update_power_pipeline_2d(
    PowerPipeline2D pipeline not None,
    double[:, ::1] mean_2d not None,
    double[:, ::1] var_2d not None,
    object mask_tasks=None,
):
    """
    Bulk-accumulate (mean_2d, var_2d) into PowerPipeline2D/RadiancePipeline2D
    _working_* buffers.
    """
    cdef:
        int nx = mean_2d.shape[0]
        int ny = mean_2d.shape[1]
        int x, y
        double[:, ::1] wm = pipeline._working_mean
        double[:, ::1] wv = pipeline._working_variance
        char[:, ::1] wt = pipeline._working_touched

    if mask_tasks is None:
        for x in range(nx):
            for y in range(ny):
                wm[x, y] += mean_2d[x, y]
                wv[x, y] += var_2d[x, y]
                wt[x, y] = 1
    else:
        for x, y in mask_tasks:
            wm[x, y] += mean_2d[x, y]
            wv[x, y] += var_2d[x, y]
            wt[x, y] = 1


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
def bulk_update_power_pipeline_2d_coords(
    PowerPipeline2D pipeline not None,
    uint32_t[:, ::1] coords not None,
    double[::1] mean_1d not None,
    double[::1] var_1d not None,
    double scale,
):
    """Bulk-accumulate sparse task-list (mean, var) into PowerPipeline2D/RadiancePipeline2D."""
    cdef:
        Py_ssize_t i, n = coords.shape[0]
        uint32_t x, y
        double s2 = scale * scale
        double[:, ::1] wm = pipeline._working_mean
        double[:, ::1] wv = pipeline._working_variance
        char[:, ::1] wt = pipeline._working_touched

    for i in range(n):
        x = coords[i, 0]
        y = coords[i, 1]
        wm[x, y] += mean_1d[i] * scale
        wv[x, y] += var_1d[i] * s2
        wt[x, y] = 1


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
def bulk_update_rgb_pipeline_2d(
    RGBPipeline2D pipeline not None,
    uint32_t[:, ::1] coords not None,
    double[::1] mean_1d not None,
    double[::1] var_1d not None,
    double scale_x,
    double scale_y,
    double scale_z,
):
    """Bulk-accumulate sparse task-list monochromatic radiance into RGBPipeline2D XYZ buffers."""
    cdef:
        Py_ssize_t i, n = coords.shape[0]
        uint32_t x, y
        double m, v
        double sx2 = scale_x * scale_x
        double sy2 = scale_y * scale_y
        double sz2 = scale_z * scale_z
        double[:, :, ::1] wm = pipeline._working_mean
        double[:, :, ::1] wv = pipeline._working_variance
        char[:, ::1] wt = pipeline._working_touched

    for i in range(n):
        x = coords[i, 0]
        y = coords[i, 1]
        m = mean_1d[i]
        v = var_1d[i]
        wm[x, y, 0] += m * scale_x
        wm[x, y, 1] += m * scale_y
        wm[x, y, 2] += m * scale_z
        wv[x, y, 0] += v * sx2
        wv[x, y, 1] += v * sy2
        wv[x, y, 2] += v * sz2
        wt[x, y] = 1


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
def bulk_update_rgb_pipeline_2d_xyz(
    RGBPipeline2D pipeline not None,
    uint32_t[:, ::1] coords not None,
    double[:, ::1] mean_xyz not None,
    double[:, ::1] var_xyz not None,
    double var_scale=1.0,
):
    """Bulk-accumulate direct full-spectrum CIE XYZ (mean, var) into RGBPipeline2D."""
    cdef:
        Py_ssize_t i, n = coords.shape[0]
        uint32_t x, y
        double[:, :, ::1] wm = pipeline._working_mean
        double[:, :, ::1] wv = pipeline._working_variance
        char[:, ::1] wt = pipeline._working_touched

    for i in range(n):
        x = coords[i, 0]
        y = coords[i, 1]
        wm[x, y, 0] += mean_xyz[i, 0]
        wm[x, y, 1] += mean_xyz[i, 1]
        wm[x, y, 2] += mean_xyz[i, 2]
        wv[x, y, 0] += var_xyz[i, 0] * var_scale
        wv[x, y, 1] += var_xyz[i, 1] * var_scale
        wv[x, y, 2] += var_xyz[i, 2] * var_scale
        wt[x, y] = 1


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
def bulk_update_spectral_pipeline_2d(
    SpectralPowerPipeline2D pipeline not None,
    int slice_id,
    uint32_t[:, ::1] coords not None,
    double[:, ::1] mean_2d not None,
    double[:, ::1] var_2d not None,
    double scale,
    int samples,
):
    """Bulk-accumulate per-pixel spectra into SpectralPowerPipeline2D / SpectralRadiancePipeline2D."""
    cdef:
        SpectralSlice sl = <SpectralSlice> pipeline._spectral_slices[slice_id]
        Py_ssize_t i, n = coords.shape[0]
        int b, nb = sl.bins, off = sl.offset
        uint32_t x, y
        double s2 = scale * scale

    if scale == 1.0:
        for i in range(n):
            x = coords[i, 0]
            y = coords[i, 1]
            for b in range(nb):
                pipeline.frame.combine_samples(x, y, off + b, mean_2d[i, b], var_2d[i, b], samples)
    else:
        for i in range(n):
            x = coords[i, 0]
            y = coords[i, 1]
            for b in range(nb):
                pipeline.frame.combine_samples(x, y, off + b, mean_2d[i, b] * scale, var_2d[i, b] * s2, samples)


def bulk_update_observer_stats(_ObserverBase observer not None, uint64_t total_rays, uint64_t n_tasks):
    """Update Raysect observer ray/task statistics in a single call."""
    if observer.quiet or n_tasks == 0:
        return
    observer._stats_completed_tasks += n_tasks - 1
    observer._stats_ray_count += total_rays
    observer._stats_total_rays += total_rays
    observer._update_statistics(0)
