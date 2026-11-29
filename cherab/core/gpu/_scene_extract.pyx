# cython: language_level=3

"""
Fast Cython extraction, spectral channel emissivity baking, and bulk-update
helpers for CHERAB GPU rendering backends.
"""

from libc.stdint cimport uint32_t, uint64_t
from libc.string cimport memcpy, memset
import numpy as np
cimport numpy as np
cimport cython

from raysect.core.math.function.float.function2d.interpolate.common cimport MeshKDTree2D
from raysect.core.math.function.float.function3d.constant cimport Constant3D
from raysect.core.math.function.vector3d.function3d.constant import Constant3D as VectorConstant3D
from raysect.optical cimport Point3D, Vector3D, Spectrum, new_point3d, new_vector3d
from raysect.optical.observer.pipeline.mono.power cimport PowerPipeline0D, PowerPipeline2D
from raysect.optical.observer.pipeline.rgb cimport RGBPipeline2D
from raysect.optical.observer.base.observer cimport _ObserverBase

from cherab.core.distribution cimport DistributionFunction, Maxwellian, ZeroDistribution
from cherab.core.math cimport Function2D, Function3D, VectorFunction3D
from cherab.core.math.mappers cimport AxisymmetricMapper, VectorAxisymmetricMapper
from cherab.core.model.lineshape.doppler cimport thermal_broadening
from cherab.core.model.lineshape.gaussian cimport GaussianLine
from cherab.core.model.lineshape.zeeman cimport ZeemanTriplet
from cherab.core.model.plasma.total_radiated_power cimport TotalRadiatedPower
from cherab.core.model.plasma.impact_excitation cimport ExcitationLine
from cherab.core.model.plasma.recombination cimport RecombinationLine
from cherab.core.model.plasma.thermal_cx cimport ThermalCXLine
from cherab.core.model.plasma.bremsstrahlung cimport Bremsstrahlung
from cherab.core.plasma.material cimport PlasmaMaterial
from cherab.core.plasma.model cimport PlasmaModel
from cherab.core.species cimport Species
from cherab.core.utility.constants cimport RECIP_4_PI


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
        type(m) in (TotalRadiatedPower, ExcitationLine, RecombinationLine, ThermalCXLine, Bremsstrahlung)
        and (getattr(m, "__dict__", None) is None or "emission" not in m.__dict__)
        for m in pm._models
    )
    has_line_models = any(
        type(m) in (ExcitationLine, RecombinationLine, ThermalCXLine)
        for m in pm._models
    )

    kd = pm._shared_kdtree
    piecewise_const = False
    if kd is not None and all_supported:
        if pm._all_total_radiated_power:
            piecewise_const = bool(pm._kdtree_piecewise_constant)
            cm_obj = pm._cell_map
        else:
            # Verify ne, te, and all plasma species densities & temperatures share kd
            piecewise_const = (
                _is_func3d_const_on_kd(pm._ne_func, kd)
                and _is_func3d_const_on_kd(pm._te_func, kd)
            )
            if piecewise_const:
                for sp in pm._plasma.composition:
                    if not _is_dist_const_on_kd(sp.distribution, kd, True):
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
                    if _func3d_shares_cm(pm._te_func, cand_cm) and all(
                        _dist_shares_cm(sp.distribution, cand_cm, True)
                        for sp in pm._plasma.composition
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
        type(m) in (ExcitationLine, RecombinationLine, ThermalCXLine)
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
        dict line_group_map = {}
        list cont_models = []
        list trp_models = []
        list vel_axisym_flags = []
        list line_wl_list = []
        list line_type_list = []
        list line_pol_list = []
        list line_mass_list = []
        double wl_margin, rad_m
        object grp_key
        int g_idx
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

        if type(ls) is GaussianLine:
            ltype = 0
            lpol = 2
        elif type(ls) is ZeemanTriplet:
            ltype = 1
            pol_str = ls.polarisation
            lpol = 0 if pol_str == "pi" else (1 if pol_str == "sigma" else 2)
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
        # (conservative +-5% / +-15 nm margin preserves any physical Doppler/Zeeman shift)
        wl_margin = max(15.0, 0.05 * float(wl_m))
        if float(wl_m) < min_wl - wl_margin or float(wl_m) > max_wl + wl_margin:
            continue

        if ltype == 1:
            has_bfield = True

        # Merge co-located line models sharing identical (wl, mass, lineshape, pol, species dist)
        grp_key = (round(float(wl_m), 9), round(float(mass_m), 9), int(ltype), int(lpol), id(dist_t))
        if grp_key in line_group_map:
            g_idx = line_group_map[grp_key]
            line_groups[g_idx].append(m)
        else:
            line_group_map[grp_key] = len(line_groups)
            line_groups.append([m])
            line_dists.append(dist_t)
            vel_axisym_flags.append(v_ax)
            line_wl_list.append(float(wl_m))
            line_type_list.append(int(ltype))
            line_pol_list.append(int(lpol))
            line_mass_list.append(float(mass_m))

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

    cdef np.ndarray line_rad_sig_arr = np.zeros((nt, n_lines_alloc, 2), dtype=np.float32)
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
            if ni > 0.0:
                for m in line_groups[l_idx]:
                    rad_m = 0.0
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
                    rad += rad_m

            if rad > 0.0:
                ts = dist_t.effective_temperature(r, 0.0, z)
                if ts > 0.0:
                    sig = thermal_broadening(line_wl_list[l_idx], ts, line_mass_list[l_idx])
                    v3 = dist_t.bulk_velocity(r, 0.0, z)
                    lrs_mv[t, l_idx, 0] = <float> rad
                    lrs_mv[t, l_idx, 1] = <float> sig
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
        "line_rad_sigma": line_rad_sig_arr,
        "line_vel": line_vel_arr,
        "has_bfield": 1 if has_bfield else 0,
        "tri_bfield": tri_bfield_arr,
        "has_continuum": 1 if has_continuum else 0,
        "tri_cont": tri_cont_arr,
        "tri_flags": tri_flags_arr,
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


def bulk_update_observer_stats(_ObserverBase observer not None, uint64_t total_rays, uint64_t n_tasks):
    """Update Raysect observer ray/task statistics in a single call."""
    if observer.quiet or n_tasks == 0:
        return
    observer._stats_completed_tasks += n_tasks - 1
    observer._stats_ray_count += total_rays
    observer._stats_total_rays += total_rays
    observer._update_statistics(0)
