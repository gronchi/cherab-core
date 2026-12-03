# Copyright (c) 2026, CHERAB Project
# Phase 4 polarimetry tools: Mueller transfer operators & surface prior-ensemble propagation.

"""
Polarimetric synthetic-diagnostic tools:

- ``compute_mueller_transfer_operator``: Precomputes the linear Mueller transfer
  operator ``g_{d,v,a}(lambda) in R^4`` mapping direction-independent transition
  emissivities ``eps_{v,a}(lambda)`` (for ``a in {pi, sigma-, sigma+}``) to
  detector Stokes spectra ``S_d(lambda)`` across direct and reflected wall paths.
- ``apply_mueller_transfer_operator``: Evaluates ``S_d = sum_{v,a} g_{dva} eps_{v,a}``.
- ``run_surface_prior_ensemble``: Propagates an ensemble of correlated surface-state
  priors (Families A-D) through polarized and scalar synthetic diagnostics to
  report medians and credible intervals of ``f_refl(lambda)`` and ``delta_pol(lambda)``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from raysect.core import Point3D, Vector3D
from raysect.optical import (
    Ray,
    StokesSpectrum,
    axes_rotation_mueller,
    default_ref_axis,
    trace_stokes,
)
from raysect.optical.observer.stokes import observe_stokes_0d


def _unit_zeeman_stokes(comp_idx: int, cos_t: float, sin_sqr: float, c2: float, s2: float) -> np.ndarray:
    """
    Unit-strength Stokes emission pattern S_hat_a(k, B) rotated into the ray frame:
      comp_idx == 0: pi     -> [0.5*sin^2,  +0.5*sin^2, 0, 0] (in e_par)
      comp_idx == 1: sigma- -> [0.25*(1+cos^2), -0.25*sin^2, 0, -0.5*cos]
      comp_idx == 2: sigma+ -> [0.25*(1+cos^2), -0.25*sin^2, 0, +0.5*cos]
    """
    if comp_idx == 0:
        I = 0.5 * sin_sqr
        Q_loc = I
        V = 0.0
    elif comp_idx == 1:
        I = 0.25 * (1.0 + cos_t * cos_t)
        Q_loc = -0.25 * sin_sqr
        V = -0.5 * cos_t
    else:
        I = 0.25 * (1.0 + cos_t * cos_t)
        Q_loc = -0.25 * sin_sqr
        V = 0.5 * cos_t
    return np.array([I, c2 * Q_loc, s2 * Q_loc, V], dtype=np.float64)


class _VoxelTransferVolume:
    """Internal helper volume material that records path Mueller weights per voxel & component."""

    def __init__(self, voxel_locator: Callable[[Point3D], int], b_field_fn: Callable[[Point3D], Vector3D],
                 n_voxels: int, step: float, accum_G: np.ndarray, det_idx: int):
        self.voxel_locator = voxel_locator
        self.b_field_fn = b_field_fn
        self.n_voxels = n_voxels
        self.step = float(step)
        self.accum_G = accum_G  # shape (n_det, n_voxels, 3, 4, bins)
        self.det_idx = det_idx

    def accumulate_segment(self, start: Point3D, end: Point3D, k_fwd: Vector3D, e1_ray: Vector3D, M_path: np.ndarray):
        seg = start.vector_to(end)
        length = seg.length
        if length <= 0.0:
            return
        n_steps = max(1, int(math.ceil(length / self.step)))
        ds = length / n_steps
        for s in range(n_steps):
            t = (s + 0.5) / n_steps
            pt = Point3D(start.x + t * seg.x, start.y + t * seg.y, start.z + t * seg.z)
            vid = self.voxel_locator(pt)
            if vid < 0 or vid >= self.n_voxels:
                continue
            b_vec = self.b_field_fn(pt)
            b_mag = b_vec.length
            if b_mag > 1e-12:
                b_hat = b_vec * (1.0 / b_mag)
                cos_t = max(-1.0, min(1.0, b_hat.dot(k_fwd)))
                sin_sqr = max(0.0, 1.0 - cos_t * cos_t)
                sin_t = math.sqrt(sin_sqr)
                e_par = (b_hat - k_fwd * cos_t).normalise() if sin_t > 1e-9 else default_ref_axis(k_fwd)
                R = axes_rotation_mueller(k_fwd, e_par, e1_ray)
                c2, s2 = R[1, 1], R[2, 1]
            else:
                cos_t, sin_sqr, c2, s2 = 0.0, 1.0, 1.0, 0.0

            for a in range(3):
                s_hat = _unit_zeeman_stokes(a, cos_t, sin_sqr, c2, s2) * ds
                # M_path: (bins, 4, 4), s_hat: (4,) -> (4, bins)
                self.accum_G[self.det_idx, vid, a] += np.einsum("bij,j->ib", M_path, s_hat)


def compute_mueller_transfer_operator(
    world,
    rays: Sequence[Ray],
    voxel_locator: Callable[[Point3D], int],
    n_voxels: int,
    b_field_fn: Callable[[Point3D], Vector3D],
    ref_axes: Optional[Sequence[Optional[Vector3D]]] = None,
    detector_muellers: Optional[Sequence[Optional[np.ndarray]]] = None,
    step: float = 0.01,
    samples_per_ray: int = 1,
    max_depth: Optional[int] = None,
) -> np.ndarray:
    """
    Compute the polarized Mueller transfer operator ``G`` of shape
    ``(n_det, n_voxels, 3, 4, bins)`` where axis 2 indexes ``(pi, sigma-, sigma+)``
    and axis 3 indexes ``(I, Q, U, V)``.

    For any voxel-resolved scalar emissivities ``eps`` of shape ``(n_voxels, 3, bins)``,
    the resulting detector Stokes spectra are:
        ``S_d = apply_mueller_transfer_operator(G, eps)``  (shape ``(n_det, 4, bins)``).
    """
    from raysect.optical.stokes import (
        conductor_fresnel_mueller_array,
        dielectric_fresnel_mueller_array,
        s_axis,
    )
    from raysect.optical.stokes_trace import (
        _sample_cosine_hemisphere,
        _sample_ggx_half_vector,
        _smith_g1_ggx,
    )

    n_det = len(rays)
    if n_det == 0:
        raise ValueError("rays must be non-empty.")
    bins = rays[0].bins
    min_wl = rays[0].min_wavelength
    max_wl = rays[0].max_wavelength
    G = np.zeros((n_det, n_voxels, 3, 4, bins), dtype=np.float64)

    for d_idx, base_ray in enumerate(rays):
        lim_depth = base_ray.max_depth if max_depth is None else int(max_depth)
        ref0 = ref_axes[d_idx] if ref_axes is not None else None
        dm0 = detector_muellers[d_idx] if detector_muellers is not None else None
        vol = _VoxelTransferVolume(voxel_locator, b_field_fn, n_voxels, step, G, d_idx)

        for _ in range(samples_per_ray):
            k_fwd0 = (-base_ray.direction).normalise()
            if ref0 is None:
                cur_e1 = default_ref_axis(k_fwd0)
            else:
                proj = ref0 - k_fwd0 * ref0.dot(k_fwd0)
                cur_e1 = proj.normalise() if proj.length > 1e-12 else default_ref_axis(k_fwd0)

            M_path = np.broadcast_to(np.eye(4, dtype=np.float64), (bins, 4, 4)).copy()
            if dm0 is not None:
                dm = np.ascontiguousarray(dm0, dtype=np.float64)
                M_path = np.broadcast_to(dm, (bins, 4, 4)).copy() if dm.ndim == 2 else dm.copy()

            cur_ray = base_ray
            depth = 0
            for _seg in range(max(64, (lim_depth + 1) * 8)):
                k_fwd = (-cur_ray.direction).normalise()
                hit = world.hit(cur_ray)
                if hit is None:
                    break
                hit_w = hit.hit_point.transform(hit.primitive_to_world)
                vol.accumulate_segment(cur_ray.origin, hit_w, k_fwd, cur_e1, M_path)

                mat = hit.primitive.material
                if mat is None:
                    nxt = (
                        hit.outside_point.transform(hit.primitive_to_world)
                        if hit.exiting
                        else hit.inside_point.transform(hit.primitive_to_world)
                    )
                    cur_ray = cur_ray.spawn_daughter(nxt, cur_ray.direction)
                    continue

                mat_name = type(mat).__name__
                n_w = hit.normal.transform(hit.primitive_to_world).normalise()
                n_vec = Vector3D(n_w.x, n_w.y, n_w.z)
                n_face = -n_vec if n_vec.dot(k_fwd) < 0.0 else n_vec
                exiting_geom = bool(hit.exiting)
                refl_origin = (
                    hit.inside_point.transform(hit.primitive_to_world)
                    if exiting_geom
                    else hit.outside_point.transform(hit.primitive_to_world)
                )
                trans_origin = (
                    hit.outside_point.transform(hit.primitive_to_world)
                    if exiting_geom
                    else hit.inside_point.transform(hit.primitive_to_world)
                )

                if hasattr(mat, "evaluate_stokes_surface"):
                    _, d_next, next_orig, M_surf, next_e1 = mat.evaluate_stokes_surface(
                        world, cur_ray, hit, k_fwd, cur_e1, n_face, refl_origin, trans_origin
                    )
                    if d_next is None or depth >= lim_depth:
                        break
                    M_path = np.einsum("bij,bjk->bik", M_path, M_surf)
                    cur_ray = cur_ray.spawn_daughter(next_orig, d_next)
                    cur_e1 = next_e1
                    depth += 1
                    continue

                if mat_name in ("PlasmaMaterial", "BeamMaterial", "RadiationFunction", "VolumeTransform", "NullSurface", "NullMaterial"):
                    cur_ray = cur_ray.spawn_daughter(trans_origin, cur_ray.direction)
                    continue

                if mat_name in ("AbsorbingSurface", "UniformSurfaceEmitter") or depth >= lim_depth:
                    break

                if mat_name == "Conductor":
                    cos_i = max(0.0, min(1.0, n_face.dot(k_fwd)))
                    d_next = (n_face * (2.0 * cos_i) - k_fwd).normalise()
                    s_vec = s_axis(-d_next, n_face)
                    R_out = axes_rotation_mueller(k_fwd, s_vec, cur_e1)
                    M_F = conductor_fresnel_mueller_array(
                        cos_i, mat.index.sample(min_wl, max_wl, bins), mat.extinction.sample(min_wl, max_wl, bins)
                    )
                    M_path = np.einsum("bij,bjk->bik", M_path, np.einsum("ij,bjk->bik", R_out, M_F))
                    cur_e1 = s_vec
                    cur_ray = cur_ray.spawn_daughter(refl_origin, d_next)
                    depth += 1
                elif mat_name == "RoughConductor":
                    rough = float(mat.roughness)
                    r2 = rough * rough
                    cos_o = n_face.dot(k_fwd)
                    if cos_o <= 1e-12:
                        break
                    h = _sample_ggx_half_vector(n_face, rough)
                    cos_oh = k_fwd.dot(h)
                    if cos_oh <= 1e-12:
                        break
                    d_next = (h * (2.0 * cos_oh) - k_fwd).normalise()
                    cos_i_m = n_face.dot(d_next)
                    if cos_i_m <= 1e-12:
                        break
                    G_sm = _smith_g1_ggx(cos_o, r2) * _smith_g1_ggx(cos_i_m, r2)
                    weight = (G_sm * cos_oh) / (cos_o * max(1e-12, n_face.dot(h)))
                    s_vec = s_axis(-d_next, h)
                    R_out = axes_rotation_mueller(k_fwd, s_vec, cur_e1)
                    M_F = conductor_fresnel_mueller_array(
                        cos_oh, mat.index.sample(min_wl, max_wl, bins), mat.extinction.sample(min_wl, max_wl, bins)
                    )
                    M_path = np.einsum("bij,bjk->bik", M_path, np.einsum("ij,bjk->bik", R_out, M_F) * weight)
                    cur_e1 = s_vec
                    cur_ray = cur_ray.spawn_daughter(refl_origin, d_next)
                    depth += 1
                elif mat_name == "Lambert":
                    d_next = _sample_cosine_hemisphere(n_face)
                    refl_sf = getattr(mat, "reflectivity", getattr(mat, "albedo", None))
                    alb = refl_sf.sample(min_wl, max_wl, bins) if (refl_sf is not None and hasattr(refl_sf, "sample")) else np.full(bins, 0.5)
                    M_dep = np.zeros((bins, 4, 4), dtype=np.float64)
                    M_dep[:, 0, 0] = alb
                    M_path = np.einsum("bij,bjk->bik", M_path, M_dep)
                    cur_e1 = default_ref_axis(-d_next)
                    cur_ray = cur_ray.spawn_daughter(refl_origin, d_next)
                    depth += 1
                elif mat_name == "Dielectric":
                    cos_i = max(0.0, min(1.0, n_face.dot(k_fwd)))
                    n_int = mat.index.sample(min_wl, max_wl, bins)
                    n_ext = mat.external_index.sample(min_wl, max_wl, bins)
                    if exiting_geom:
                        eta_i, eta_t = n_int, n_ext
                    else:
                        eta_i, eta_t = n_ext, n_int

                    M_refl, M_trans, r_unpol = dielectric_fresnel_mueller_array(cos_i, eta_i, eta_t)
                    p_refl = float(np.clip(r_unpol[bins // 2], 0.0, 1.0))
                    if random.random() < p_refl:
                        d_next = (n_face * (2.0 * cos_i) - k_fwd).normalise()
                        s_vec = s_axis(-d_next, n_face)
                        R_out = axes_rotation_mueller(k_fwd, s_vec, cur_e1)
                        M_step = np.einsum("ij,bjk->bik", R_out, M_refl) / max(p_refl, 1e-12)
                        M_path = np.einsum("bij,bjk->bik", M_path, M_step)
                        cur_e1 = s_vec
                        cur_ray = cur_ray.spawn_daughter(refl_origin, d_next)
                    else:
                        eta = float(eta_i[bins // 2] / eta_t[bins // 2])
                        sin_t2 = eta * eta * max(0.0, 1.0 - cos_i * cos_i)
                        if sin_t2 >= 1.0:
                            break
                        cos_t = math.sqrt(1.0 - sin_t2)
                        d_next = ((-k_fwd) * eta + n_face * (eta * cos_i - cos_t)).normalise()
                        s_vec = s_axis(-d_next, n_face)
                        R_out = axes_rotation_mueller(k_fwd, s_vec, cur_e1)
                        M_step = np.einsum("ij,bjk->bik", R_out, M_trans) / max(1.0 - p_refl, 1e-12)
                        M_path = np.einsum("bij,bjk->bik", M_path, M_step)
                        cur_e1 = s_vec
                        cur_ray = cur_ray.spawn_daughter(trans_origin, d_next)
                    depth += 1
                else:
                    break

        G[d_idx] /= float(samples_per_ray)

    return G


def apply_mueller_transfer_operator(G: np.ndarray, emissivities: np.ndarray) -> np.ndarray:
    """
    Evaluate ``S_d(lambda) = sum_{v, a} G[d, v, a, :, lambda] * emissivities[v, a, lambda]``.

    Parameters
    ----------
    G : ndarray of shape ``(n_det, n_voxels, 3, 4, bins)``
    emissivities : ndarray of shape ``(n_voxels, 3, bins)``

    Returns
    -------
    ndarray of shape ``(n_det, 4, bins)``
    """
    return np.einsum("dvacb,vab->dcb", G, emissivities)


@dataclass
class SurfaceEnsembleSummary:
    """Aggregated uncertainty summary across a correlated surface-state prior ensemble."""

    wavelengths: np.ndarray
    draw_params: List[Dict]
    I_stokes: np.ndarray          # (n_draws, bins)
    I_scalar: np.ndarray          # (n_draws, bins)
    f_refl: np.ndarray            # (n_draws, bins)
    delta_pol: np.ndarray         # (n_draws, bins)

    @property
    def f_refl_median(self) -> np.ndarray:
        return np.median(self.f_refl, axis=0)

    @property
    def f_refl_ci90(self) -> Tuple[np.ndarray, np.ndarray]:
        return np.percentile(self.f_refl, 5.0, axis=0), np.percentile(self.f_refl, 95.0, axis=0)

    @property
    def delta_pol_median(self) -> np.ndarray:
        return np.median(self.delta_pol, axis=0)

    @property
    def delta_pol_ci90(self) -> Tuple[np.ndarray, np.ndarray]:
        return np.percentile(self.delta_pol, 5.0, axis=0), np.percentile(self.delta_pol, 95.0, axis=0)

    @property
    def max_abs_delta_pol_idx(self) -> int:
        return int(np.argmax(np.max(np.abs(self.delta_pol), axis=1)))


def run_surface_prior_ensemble(
    build_scene_fn: Callable[[Dict], Tuple[object, object]],
    prior_draws: Sequence[Dict],
    samples: int = 32,
    max_depth: int = 3,
    ref_axis: Optional[Vector3D] = None,
    detector_mueller: Optional[np.ndarray] = None,
) -> SurfaceEnsembleSummary:
    """
    Propagate a sequence of correlated surface-model prior parameter dicts through
    both polarized Stokes transport and the reference scalar tracer.

    ``build_scene_fn(params)`` must return ``(world, observer_0d)`` for each draw.
    """
    draws = list(prior_draws)
    if not draws:
        raise ValueError("prior_draws must be non-empty.")

    I_stokes_list, I_scalar_list, f_refl_list, dpol_list = [], [], [], []
    wls = None

    for params in draws:
        world, obs = build_scene_fn(params)
        pol_res = observe_stokes_0d(
            obs,
            ref_axis=ref_axis,
            detector_mueller=detector_mueller,
            record_bounces=True,
            samples=samples,
            max_depth=max_depth,
        )
        wls = pol_res.wavelengths

        # Scalar reference on the exact same geometry & sightline (M00 / unpolarized, Eq. 12)
        sc_res = observe_stokes_0d(
            obs,
            ref_axis=ref_axis,
            detector_mueller=detector_mueller,
            record_bounces=False,
            samples=samples,
            max_depth=max_depth,
            scalar_mode=True,
        )
        sc_mean = sc_res.I

        I_stokes_list.append(pol_res.I)
        I_scalar_list.append(sc_mean)
        f_refl_list.append(pol_res.f_refl())
        dpol_list.append(pol_res.delta_pol(sc_mean))

    return SurfaceEnsembleSummary(
        wavelengths=wls,
        draw_params=draws,
        I_stokes=np.stack(I_stokes_list, axis=0),
        I_scalar=np.stack(I_scalar_list, axis=0),
        f_refl=np.stack(f_refl_list, axis=0),
        delta_pol=np.stack(dpol_list, axis=0),
    )


@dataclass
class WallCalibrationResult:
    """Result of polarimetric wall-surface parameter recovery (Phase 5 / V&V Gate 8)."""

    param_names: Tuple[str, ...]
    values: np.ndarray
    uncertainties: np.ndarray
    residuals: np.ndarray
    chi2_red: float
    success: bool
    message: str

    def as_dict(self) -> Dict[str, float]:
        return {k: float(v) for k, v in zip(self.param_names, self.values)}

    def uncertainties_dict(self) -> Dict[str, float]:
        return {k: float(u) for k, u in zip(self.param_names, self.uncertainties)}


def fit_wall_surface_parameters(
    forward_model: Callable[[np.ndarray], np.ndarray],
    y_obs: np.ndarray,
    p0: Sequence[float],
    param_names: Sequence[str],
    bounds: Tuple[Sequence[float], Sequence[float]] = (-np.inf, np.inf),
    y_sigma: Optional[np.ndarray] = None,
) -> WallCalibrationResult:
    """
    Recover wall-surface parameters from polarimetric Stokes / Mueller observations
    via bounded weighted nonlinear least squares.

    Parameters
    ----------
    forward_model : callable
        Maps a 1D parameter vector ``theta`` to predicted observation array matching ``y_obs``.
    y_obs : ndarray
        Measured polarimetric observables (e.g. stacked ``[I, Q, U, V]`` across views/angles).
    p0 : sequence of float
        Initial parameter guess.
    param_names : sequence of str
        Names corresponding to ``p0``.
    bounds : (lower, upper)
        Parameter bounds passed to ``scipy.optimize.least_squares``.
    y_sigma : ndarray, optional
        1-sigma measurement uncertainties matching ``y_obs`` (defaults to 1.0).
    """
    from scipy.optimize import least_squares

    obs = np.asarray(y_obs, dtype=np.float64).ravel()
    sig = np.ones_like(obs) if y_sigma is None else np.asarray(y_sigma, dtype=np.float64).ravel()
    sig = np.where(sig > 0.0, sig, 1.0)
    x0 = np.asarray(p0, dtype=np.float64)

    def _resid(theta):
        pred = np.asarray(forward_model(theta), dtype=np.float64).ravel()
        return (pred - obs) / sig

    res = least_squares(_resid, x0, bounds=bounds, method="trf")
    dof = max(1, obs.size - x0.size)
    chi2_red = float(np.sum(res.fun ** 2) / dof)

    # Approximate parameter covariance from Gauss-Newton Jacobian (J^T J)^-1 * s^2
    J = res.jac
    try:
        jtj = J.T @ J
        cov = np.linalg.pinv(jtj) * (1.0 if y_sigma is not None else chi2_red)
        unc = np.sqrt(np.maximum(0.0, np.diag(cov)))
    except Exception:
        unc = np.full_like(res.x, np.nan)

    return WallCalibrationResult(
        param_names=tuple(param_names),
        values=res.x.copy(),
        uncertainties=unc,
        residuals=res.fun.copy(),
        chi2_red=chi2_red,
        success=bool(res.success),
        message=str(res.message),
    )


def fit_conductor_nk_from_mueller(
    angles_rad: Sequence[float],
    input_stokes: np.ndarray,
    measured_stokes: np.ndarray,
    p0: Tuple[float, float, float, float] = (3.0, 3.0, 0.9, 0.05),
    fit_mixture: bool = False,
    sigma: Optional[np.ndarray] = None,
) -> WallCalibrationResult:
    """
    Recover complex refractive index ``(n, k)`` — and optionally specular/diffuse
    mixture parameters ``(f_spec, rho_diff)`` — from angle-resolved active
    polarimetric illumination measurements (e.g. coupon or in-vessel calibration).

    Parameters
    ----------
    angles_rad : sequence of float
        Incidence angles theta_i in radians.
    input_stokes : ndarray of shape ``(n_states, 4)``
        Known probe Stokes vectors in the local (s, p) plane.
    measured_stokes : ndarray of shape ``(n_angles, n_states, 4)``
        Measured reflected Stokes vectors for each (angle, probe_state).
    p0 : tuple
        Initial guess ``(n, k)`` when ``fit_mixture=False`` or
        ``(n, k, f_spec, rho_diff)`` when ``fit_mixture=True``.
    fit_mixture : bool
        If True, fit the Family-C model ``M = f_spec * M_F(n, k) + (1 - f_spec) * diag(rho_diff, 0, 0, 0)``.
    sigma : ndarray, optional
        1-sigma uncertainties matching ``measured_stokes``.
    """
    from raysect.optical.stokes import conductor_fresnel_mueller

    angles = np.asarray(angles_rad, dtype=np.float64)
    s_in = np.asarray(input_stokes, dtype=np.float64)
    y_obs = np.asarray(measured_stokes, dtype=np.float64)

    if fit_mixture:
        names = ("n", "k", "f_spec", "rho_diff")
        init = p0[:4]
        bounds = ([0.1, 0.01, 0.0, 0.0], [20.0, 20.0, 1.0, 1.0])

        def _fwd(theta):
            n_val, k_val, f_spec, rho_d = theta
            out = np.empty((len(angles), len(s_in), 4), dtype=np.float64)
            M_dep = np.zeros((4, 4), dtype=np.float64)
            M_dep[0, 0] = rho_d
            for ia, th in enumerate(angles):
                M = f_spec * conductor_fresnel_mueller(th, n_val, k_val) + (1.0 - f_spec) * M_dep
                out[ia] = s_in @ M.T
            return out
    else:
        names = ("n", "k")
        init = p0[:2]
        bounds = ([0.1, 0.01], [20.0, 20.0])

        def _fwd(theta):
            n_val, k_val = theta
            out = np.empty((len(angles), len(s_in), 4), dtype=np.float64)
            for ia, th in enumerate(angles):
                M = conductor_fresnel_mueller(th, n_val, k_val)
                out[ia] = s_in @ M.T
            return out

    return fit_wall_surface_parameters(_fwd, y_obs, init, names, bounds=bounds, y_sigma=sigma)
