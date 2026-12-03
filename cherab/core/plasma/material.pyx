# Copyright 2016-2018 Euratom
# Copyright 2016-2018 United Kingdom Atomic Energy Authority
# Copyright 2016-2018 Centro de Investigaciones Energéticas, Medioambientales y Tecnológicas
#
# Licensed under the EUPL, Version 1.1 or – as soon they will be approved by the
# European Commission - subsequent versions of the EUPL (the "Licence");
# You may not use this work except in compliance with the Licence.
# You may obtain a copy of the Licence at:
#
# https://joinup.ec.europa.eu/software/page/eupl5
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the Licence is distributed on an "AS IS" basis, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied.
#
# See the Licence for the specific language governing permissions and limitations
# under the Licence.

from libc.math cimport sqrt, floor
import numpy as np
cimport numpy as np
from libc.math cimport ceil
from raysect.core.boundingbox cimport BoundingBox2D
from raysect.core.math.affinematrix cimport _mat4_is_identity
from raysect.core.math.function.float.function3d.constant cimport Constant3D
from raysect.optical cimport World, Primitive, Ray, Spectrum, SpectralFunction, Point3D, Vector3D, AffineMatrix3D, new_point3d, new_vector3d
from raysect.optical.material.emitter cimport InhomogeneousVolumeEmitter
from raysect.optical.material.emitter.inhomogeneous cimport VolumeIntegrator, NumericalIntegrator
from cherab.core.plasma.model cimport PlasmaModel
from cherab.core.species cimport Species
from cherab.core.distribution cimport DistributionFunction, Maxwellian, ZeroDistribution
from cherab.core.math.mappers cimport AxisymmetricMapper
from cherab.core.model.plasma.total_radiated_power cimport TotalRadiatedPower
from cherab.core.model.plasma.impact_excitation cimport ExcitationLine
from cherab.core.model.plasma.recombination cimport RecombinationLine
from cherab.core.model.plasma.thermal_cx cimport ThermalCXLine
from cherab.core.model.plasma.bremsstrahlung cimport Bremsstrahlung
from cherab.core.utility.constants cimport RECIP_4_PI
cimport cython


cdef bint _is_func3d_constant_on_kdtree(Function3D func3d, MeshKDTree2D kd):
    cdef object f2d
    if type(func3d) is AxisymmetricMapper:
        f2d = (<AxisymmetricMapper> func3d).function2d
        return getattr(f2d, '_mesh_kdtree', None) is kd and bool(getattr(f2d, '_is_piecewise_constant_on_kdtree', False))
    if isinstance(func3d, Constant3D):
        return True
    return False


cdef bint _is_dist_constant_on_kdtree(DistributionFunction dist, MeshKDTree2D kd):
    if type(dist) is ZeroDistribution:
        return True
    if type(dist) is Maxwellian:
        return _is_func3d_constant_on_kdtree((<Maxwellian> dist)._density, kd)
    return False


cdef bint _func3d_shares_cell_map(Function3D func3d, object cell_map):
    cdef object f2d
    if type(func3d) is AxisymmetricMapper:
        f2d = (<AxisymmetricMapper> func3d).function2d
        return getattr(f2d, '_mesh_cell_map', None) is cell_map
    if isinstance(func3d, Constant3D):
        return True
    return False


cdef bint _dist_shares_cell_map(DistributionFunction dist, object cell_map):
    if type(dist) is ZeroDistribution:
        return True
    if type(dist) is Maxwellian:
        return _func3d_shares_cell_map((<Maxwellian> dist)._density, cell_map)
    return False


@cython.cdivision(True)
cdef inline int _advance_from_empty_leaf(
    int k, int intervals,
    double px, double py, double pz, double r2,
    double dpx, double dpy, double dpz, double a,
    double r0, double r1, double z0, double z1
) noexcept nogil:
    cdef:
        double du_z, du_r, du_in, du, bk, q, disc, r0_sq, r1_sq
        int skip

    if dpz > 0.0:
        du_z = (z1 - pz) / dpz
    elif dpz < 0.0:
        du_z = (z0 - pz) / dpz
    else:
        du_z = 1e300

    if a == 0.0:
        du_r = 1e300
    else:
        bk = 2.0 * (px * dpx + py * dpy)
        r1_sq = r1 * r1
        q = r1_sq - r2
        if q <= 0.0:
            du_r = 0.0
        else:
            disc = bk * bk + 4.0 * a * q
            if bk >= 0.0:
                du_r = (2.0 * q) / (bk + sqrt(disc))
            else:
                du_r = (-bk + sqrt(disc)) / (2.0 * a)

        if r0 > 0.0 and bk < 0.0:
            r0_sq = r0 * r0
            q = r2 - r0_sq
            if q <= 0.0:
                du_r = 0.0
            else:
                disc = bk * bk - 4.0 * a * q
                if disc > 0.0:
                    du_in = (2.0 * q) / (-bk + sqrt(disc))
                    if du_in < du_r:
                        du_r = du_in

    du = du_z if du_z < du_r else du_r
    if du > 1.0 + 1e-6:
        if du > (intervals - k) + 1e-6:
            return intervals + 1
        skip = <int> floor(du - 1e-6)
        return k + skip + 1
    return k + 1


@cython.cdivision(True)
cdef inline int _advance_outside_global_bounds(
    int k, int intervals,
    double px, double py, double pz, double r2,
    double dpx, double dpy, double dpz, double a,
    double bx0, double bx1, double by0, double by1,
    double bx0_sq, double bx1_sq
) noexcept nogil:
    """
    If (px, py, pz) is outside global KD-tree bounds [bx0, bx1] x [by0, by1],
    returns the next step index k_next >= k + 1 (or intervals + 1 if ray never enters).
    Returns -1 if the point is inside the global bounds.
    """
    cdef:
        double du, bk, q, disc
        int skip

    if pz < by0:
        if dpz <= 0.0:
            return intervals + 1
        du = (by0 - pz) / dpz
        if du > 1.0 + 1e-6:
            if du > (intervals - k) + 1e-6:
                return intervals + 1
            skip = <int> floor(du - 1e-6)
            return k + skip + 1
        return k + 1

    if pz > by1:
        if dpz >= 0.0:
            return intervals + 1
        du = (by1 - pz) / dpz
        if du > 1.0 + 1e-6:
            if du > (intervals - k) + 1e-6:
                return intervals + 1
            skip = <int> floor(du - 1e-6)
            return k + skip + 1
        return k + 1

    if bx1 < 0.0:
        return intervals + 1

    if bx0 > 0.0 and r2 < bx0_sq:
        if a == 0.0:
            return intervals + 1
        bk = 2.0 * (px * dpx + py * dpy)
        q = bx0_sq - r2
        disc = bk * bk + 4.0 * a * q
        if bk >= 0.0:
            du = (2.0 * q) / (bk + sqrt(disc))
        else:
            du = (-bk + sqrt(disc)) / (2.0 * a)
        if du > 1.0 + 1e-6:
            if du > (intervals - k) + 1e-6:
                return intervals + 1
            skip = <int> floor(du - 1e-6)
            return k + skip + 1
        return k + 1

    if r2 > bx1_sq:
        if a == 0.0:
            return intervals + 1
        bk = 2.0 * (px * dpx + py * dpy)
        if bk >= 0.0:
            return intervals + 1
        q = r2 - bx1_sq
        disc = bk * bk - 4.0 * a * q
        if disc <= 0.0:
            return intervals + 1
        du = (2.0 * q) / (-bk + sqrt(disc))
        if du > 1.0 + 1e-6:
            if du > (intervals - k) + 1e-6:
                return intervals + 1
            skip = <int> floor(du - 1e-6)
            return k + skip + 1
        return k + 1

    return -1


cdef class PlasmaMaterial(InhomogeneousVolumeEmitter):
    """Raysect Material that handles the integration of the plasma model emission."""

    def __init__(self, Plasma plasma not None, AtomicData atomic_data not None, list models not None, VolumeIntegrator integrator not None, AffineMatrix3D local_to_plasma):

        super().__init__(integrator)

        self._plasma = plasma
        self._atomic_data = atomic_data
        self._local_to_plasma = local_to_plasma

        # validate
        for model in models:
            if not isinstance(model, PlasmaModel):
                raise TypeError('Model supplied to PlasmaMaterial is not a PlasmaModel.')

        # configure models
        for model in models:
            model.plasma = plasma
            model.atomic_data = atomic_data

        self._models = models
        self._all_total_radiated_power = len(models) > 0 and all(
            type(m) is TotalRadiatedPower and (getattr(m, '__dict__', None) is None or 'emission' not in m.__dict__)
            for m in models
        )
        self._all_require_ne = len(models) > 0 and all(
            type(m) in (TotalRadiatedPower, ExcitationLine, RecombinationLine, ThermalCXLine, Bremsstrahlung)
            and (getattr(m, '__dict__', None) is None or 'emission' not in m.__dict__)
            for m in models
        )
        self._point = new_point3d(0.0, 0.0, 0.0)
        self._direction = new_vector3d(0.0, 0.0, 1.0)
        self._dir_cache_valid = False
        self._cached_dir_x = 0.0
        self._cached_dir_y = 0.0
        self._cached_dir_z = 0.0
        self._cache_loaded = False
        self._models_warmed = False
        self._electron_distribution = None
        self._ne_func = None
        self._te_func = None
        self._ne_f2d = None
        self._te_f2d = None
        self._shared_kdtree = None
        self._kdtree_zero_outside = False
        self._kdtree_piecewise_constant = False
        self._cell_map = None
        self._cell_map_mv = None
        self._plasma.notifier.add(self._change)

    def _change(self):
        self._cache_loaded = False
        self._models_warmed = False
        self._electron_distribution = None
        self._ne_func = None
        self._te_func = None
        self._ne_f2d = None
        self._te_f2d = None
        self._shared_kdtree = None
        self._kdtree_zero_outside = False
        self._kdtree_piecewise_constant = False
        self._cell_map = None
        self._cell_map_mv = None

    cdef int _populate_cache(self) except -1:
        cdef:
            TotalRadiatedPower trp_model
            Species hyd_species
            object kd_obj, cm_obj
            bint all_const, all_cell_map

        self._electron_distribution = self._plasma.get_electron_distribution()
        if type(self._electron_distribution) is Maxwellian:
            self._ne_func = (<Maxwellian> self._electron_distribution)._density
            self._te_func = (<Maxwellian> self._electron_distribution)._temperature
        else:
            self._ne_func = None
            self._te_func = None

        if self._ne_func is not None and type(self._ne_func) is AxisymmetricMapper:
            self._ne_f2d = (<AxisymmetricMapper> self._ne_func).function2d
        else:
            self._ne_f2d = None

        if self._te_func is not None and type(self._te_func) is AxisymmetricMapper:
            self._te_f2d = (<AxisymmetricMapper> self._te_func).function2d
        else:
            self._te_f2d = None

        if self._all_total_radiated_power:
            for trp_model in self._models:
                if not trp_model._cache_loaded:
                    trp_model._populate_cache()

        self._shared_kdtree = None
        self._kdtree_zero_outside = False
        self._kdtree_piecewise_constant = False
        self._cell_map = None
        self._cell_map_mv = None

        if self._ne_f2d is not None:
            kd_obj = getattr(self._ne_f2d, '_mesh_kdtree', None)
            if isinstance(kd_obj, MeshKDTree2D):
                self._shared_kdtree = <MeshKDTree2D> kd_obj
                self._kdtree_zero_outside = bool(getattr(self._ne_f2d, '_zero_outside_kdtree', False))

                if self._all_total_radiated_power and self._te_func is not None:
                    all_const = (
                        _is_func3d_constant_on_kdtree(self._ne_func, self._shared_kdtree)
                        and _is_func3d_constant_on_kdtree(self._te_func, self._shared_kdtree)
                    )
                    if all_const:
                        for trp_model in self._models:
                            if not _is_dist_constant_on_kdtree(trp_model._line_rad_dist, self._shared_kdtree):
                                all_const = False
                                break
                            if not _is_dist_constant_on_kdtree(trp_model._recom_dist, self._shared_kdtree):
                                all_const = False
                                break
                            if trp_model._prc_rate is not None:
                                for hyd_species in trp_model._hydrogen_species:
                                    if not _is_dist_constant_on_kdtree(hyd_species.distribution, self._shared_kdtree):
                                        all_const = False
                                        break
                                if not all_const:
                                    break
                    self._kdtree_piecewise_constant = all_const

                    if all_const:
                        cm_obj = getattr(self._ne_f2d, '_mesh_cell_map', None)
                        if (isinstance(cm_obj, np.ndarray) and cm_obj.ndim == 1
                                and cm_obj.shape[0] > 0
                                and cm_obj.shape[0] == self._shared_kdtree._num_triangles
                                and cm_obj.dtype == np.int32 and cm_obj.flags.c_contiguous):
                            all_cell_map = _func3d_shares_cell_map(self._te_func, cm_obj)
                            if all_cell_map:
                                for trp_model in self._models:
                                    if not _dist_shares_cell_map(trp_model._line_rad_dist, cm_obj):
                                        all_cell_map = False
                                        break
                                    if not _dist_shares_cell_map(trp_model._recom_dist, cm_obj):
                                        all_cell_map = False
                                        break
                                    if trp_model._prc_rate is not None:
                                        for hyd_species in trp_model._hydrogen_species:
                                            if not _dist_shares_cell_map(hyd_species.distribution, cm_obj):
                                                all_cell_map = False
                                                break
                                        if not all_cell_map:
                                            break
                            if all_cell_map:
                                self._cell_map = <np.ndarray> cm_obj
                                self._cell_map_mv = self._cell_map

        self._cache_loaded = True

    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.initializedcheck(False)
    @cython.cdivision(True)
    cpdef Spectrum evaluate_volume(self, Spectrum spectrum, World world,
                                   Ray ray, Primitive primitive,
                                   Point3D start_point, Point3D end_point,
                                   AffineMatrix3D world_to_primitive, AffineMatrix3D primitive_to_world):

        cdef:
            NumericalIntegrator num_int
            TotalRadiatedPower trp_model
            PlasmaModel model
            DistributionFunction prev_recom_dist
            AffineMatrix3D m = self._local_to_plasma
            MeshKDTree2D kd
            BoundingBox2D kd_bounds
            Spectrum emission_buf
            Point3D sample_pt
            Vector3D plasma_dir
            double sx, sy, sz, ex, ey, ez, vx, vy, vz, length, inv_len, dx, dy, dz, step
            double spx, spy, spz, dpx, dpy, dpz, a
            double px, py, pz, r2, r
            double bx0, bx1, by0, by1, bx0_sq, bx1_sq
            double total_power_integral, tri_power, tri_weight
            double ne, te, nhyd, ni, ni_upper, prev_ni_upper, radiance, dw, w
            double v1x, v1y, v2x, v2y, v3x, v3y, tx1, tx2, ty1, ty2, det, tnorm, x3, y3, alpha, beta
            const double *verts
            const np.int32_t *cell_map_ptr
            double *spec_ptr
            double *em_ptr
            np.int32_t i1, i2, i3, cur_cell_id, last_cell_id
            double last_cell_power
            int intervals, k, k_next, i, bins
            bint nhyd_evaluated

        # Fallback to standard integrator for custom VolumeIntegrator subclasses or non-fast-path models
        if (type(self.integrator) is not NumericalIntegrator or
            (getattr(self.integrator, '__dict__', None) is not None and 'integrate' in self.integrator.__dict__) or
            (not self._all_total_radiated_power and not self._all_require_ne)):
            return self.integrator.integrate(spectrum, world, ray, primitive, self, start_point, end_point,
                                             world_to_primitive, primitive_to_world)

        # Ensure caches are loaded and consistent with models (once per chord)
        if not self._cache_loaded:
            self._populate_cache()
        elif self._all_total_radiated_power:
            for trp_model in self._models:
                if not trp_model._cache_loaded:
                    self._populate_cache()
                    break

        # If not all TotalRadiatedPower, only use our fast-path when empty-space KD-tree skipping applies
        if not self._all_total_radiated_power:
            if self._shared_kdtree is None or not self._kdtree_zero_outside:
                return self.integrator.integrate(spectrum, world, ray, primitive, self, start_point, end_point,
                                                 world_to_primitive, primitive_to_world)

        num_int = <NumericalIntegrator> self.integrator

        # Convert start and end points to primitive local space
        if _mat4_is_identity(world_to_primitive):
            sx = start_point.x
            sy = start_point.y
            sz = start_point.z
            ex = end_point.x
            ey = end_point.y
            ez = end_point.z
        else:
            sx = (world_to_primitive.m[0][0] * start_point.x + world_to_primitive.m[0][1] * start_point.y +
                  world_to_primitive.m[0][2] * start_point.z + world_to_primitive.m[0][3])
            sy = (world_to_primitive.m[1][0] * start_point.x + world_to_primitive.m[1][1] * start_point.y +
                  world_to_primitive.m[1][2] * start_point.z + world_to_primitive.m[1][3])
            sz = (world_to_primitive.m[2][0] * start_point.x + world_to_primitive.m[2][1] * start_point.y +
                  world_to_primitive.m[2][2] * start_point.z + world_to_primitive.m[2][3])
            ex = (world_to_primitive.m[0][0] * end_point.x + world_to_primitive.m[0][1] * end_point.y +
                  world_to_primitive.m[0][2] * end_point.z + world_to_primitive.m[0][3])
            ey = (world_to_primitive.m[1][0] * end_point.x + world_to_primitive.m[1][1] * end_point.y +
                  world_to_primitive.m[1][2] * end_point.z + world_to_primitive.m[1][3])
            ez = (world_to_primitive.m[2][0] * end_point.x + world_to_primitive.m[2][1] * end_point.y +
                  world_to_primitive.m[2][2] * end_point.z + world_to_primitive.m[2][3])

        vx = ex - sx
        vy = ey - sy
        vz = ez - sz
        length = sqrt(vx * vx + vy * vy + vz * vz)
        if length == 0.0:
            return spectrum

        inv_len = 1.0 / length
        dx = vx * inv_len
        dy = vy * inv_len
        dz = vz * inv_len

        intervals = max(num_int._min_samples - 1, <int> floor(length / num_int._step))
        step = length / intervals

        # Pre-transform ray origin and per-step delta into plasma space once for the entire chord
        if m is not None:
            spx = m.m[0][0] * sx + m.m[0][1] * sy + m.m[0][2] * sz + m.m[0][3]
            spy = m.m[1][0] * sx + m.m[1][1] * sy + m.m[1][2] * sz + m.m[1][3]
            spz = m.m[2][0] * sx + m.m[2][1] * sy + m.m[2][2] * sz + m.m[2][3]
            dpx = (m.m[0][0] * dx + m.m[0][1] * dy + m.m[0][2] * dz) * step
            dpy = (m.m[1][0] * dx + m.m[1][1] * dy + m.m[1][2] * dz) * step
            dpz = (m.m[2][0] * dx + m.m[2][1] * dy + m.m[2][2] * dz) * step
        else:
            spx = sx
            spy = sy
            spz = sz
            dpx = dx * step
            dpy = dy * step
            dpz = dz * step

        # =====================================================================
        # FAST PATH 1: All TotalRadiatedPower (isotropic, spectrally flat)
        # =====================================================================
        if self._all_total_radiated_power:
            total_power_integral = 0.0

            # Sub-path 1A: Axisymmetric MeshKDTree2D with empty-space & same-triangle skipping
            if self._shared_kdtree is not None and self._kdtree_zero_outside:
                kd = self._shared_kdtree
                kd_bounds = kd.bounds
                bx0 = kd_bounds.lower.x
                bx1 = kd_bounds.upper.x
                by0 = kd_bounds.lower.y
                by1 = kd_bounds.upper.y
                bx0_sq = bx0 * bx0
                bx1_sq = bx1 * bx1
                a = dpx * dpx + dpy * dpy
                verts = &kd._vertices_mv[0, 0]
                if self._cell_map is not None:
                    cell_map_ptr = &self._cell_map_mv[0]
                else:
                    cell_map_ptr = NULL
                last_cell_id = -1
                last_cell_power = 0.0

                k = 0
                while k <= intervals:
                    px = spx + k * dpx
                    py = spy + k * dpy
                    pz = spz + k * dpz
                    r2 = px * px + py * py

                    k_next = _advance_outside_global_bounds(
                        k, intervals, px, py, pz, r2, dpx, dpy, dpz, a,
                        bx0, bx1, by0, by1, bx0_sq, bx1_sq
                    )
                    if k_next != -1:
                        k = k_next
                        continue

                    r = sqrt(r2)
                    if not kd.is_contained_xy(r, pz):
                        if kd._in_empty_leaf:
                            k = _advance_from_empty_leaf(
                                k, intervals, px, py, pz, r2, dpx, dpy, dpz, a,
                                kd._empty_min_x, kd._empty_max_x,
                                kd._empty_min_y, kd._empty_max_y
                            )
                        else:
                            k += 1
                        continue

                    # Inside a mesh triangle: reuse power density if still in the same grid cell
                    if cell_map_ptr != NULL:
                        cur_cell_id = cell_map_ptr[kd.triangle_id]
                    else:
                        cur_cell_id = -2

                    if cur_cell_id >= 0 and cur_cell_id == last_cell_id:
                        tri_power = last_cell_power
                    else:
                        tri_power = 0.0
                        ne = self._ne_f2d.evaluate(r, pz)
                        if ne > 0.0:
                            if self._te_f2d is not None:
                                te = self._te_f2d.evaluate(r, pz)
                            elif self._te_func is not None:
                                te = self._te_func.evaluate(px, py, pz)
                            else:
                                te = self._electron_distribution.effective_temperature(px, py, pz)

                            if te > 0.0:
                                nhyd = 0.0
                                nhyd_evaluated = False
                                prev_recom_dist = None
                                prev_ni_upper = 0.0

                                for trp_model in self._models:
                                    if trp_model._line_rad_dist is prev_recom_dist:
                                        ni = prev_ni_upper
                                    elif trp_model._line_rad_f2d is not None:
                                        ni = trp_model._line_rad_f2d.evaluate(r, pz)
                                    elif trp_model._line_rad_density_func is not None:
                                        ni = trp_model._line_rad_density_func.evaluate(px, py, pz)
                                    else:
                                        ni = trp_model._line_rad_dist.density(px, py, pz)

                                    if trp_model._recom_f2d is not None:
                                        ni_upper = trp_model._recom_f2d.evaluate(r, pz)
                                    elif trp_model._recom_density_func is not None:
                                        ni_upper = trp_model._recom_density_func.evaluate(px, py, pz)
                                    else:
                                        ni_upper = trp_model._recom_dist.density(px, py, pz)

                                    prev_recom_dist = trp_model._recom_dist
                                    prev_ni_upper = ni_upper

                                    if ni > 0.0 or ni_upper > 0.0:
                                        if trp_model._hydrogen_f2ds is not None:
                                            tri_power += trp_model._power_density_with_densities_rz(
                                                r, pz, ne, te, ni, ni_upper, &nhyd, &nhyd_evaluated
                                            )
                                        else:
                                            tri_power += trp_model._power_density_with_densities(
                                                px, py, pz, ne, te, ni, ni_upper, &nhyd, &nhyd_evaluated
                                            )
                        if cur_cell_id >= 0:
                            last_cell_id = cur_cell_id
                            last_cell_power = tri_power

                    if self._kdtree_piecewise_constant:
                        tri_weight = 0.5 if (k == 0 or k == intervals) else 1.0
                        i1 = kd.i1
                        i2 = kd.i2
                        i3 = kd.i3
                        v1x = verts[i1 * 2]
                        v1y = verts[i1 * 2 + 1]
                        v2x = verts[i2 * 2]
                        v2y = verts[i2 * 2 + 1]
                        v3x = verts[i3 * 2]
                        v3y = verts[i3 * 2 + 1]
                        tx1 = v1x - v3x
                        tx2 = v3x - v2x
                        ty1 = v1y - v3y
                        ty2 = v2y - v3y
                        det = tx1 * ty2 + ty1 * tx2

                        k += 1
                        if det != 0.0:
                            tnorm = 1.0 / det
                            while k <= intervals:
                                px = spx + k * dpx
                                py = spy + k * dpy
                                pz = spz + k * dpz
                                r = sqrt(px * px + py * py)
                                x3 = r - v3x
                                y3 = pz - v3y
                                alpha = tnorm * (tx2 * y3 + ty2 * x3)
                                beta = tnorm * (tx1 * y3 - ty1 * x3)
                                if alpha > 1e-12 and beta > 1e-12 and (alpha + beta) < (1.0 - 1e-12):
                                    if k == intervals:
                                        tri_weight += 0.5
                                    else:
                                        tri_weight += 1.0
                                    k += 1
                                else:
                                    break

                        if tri_power > 0.0:
                            total_power_integral += tri_weight * step * tri_power
                    else:
                        if tri_power > 0.0:
                            if k == 0 or k == intervals:
                                total_power_integral += 0.5 * step * tri_power
                            else:
                                total_power_integral += step * tri_power
                        k += 1

            # Sub-path 1B: General TotalRadiatedPower (non-KDTree 3D functions)
            else:
                for k in range(intervals + 1):
                    px = spx + k * dpx
                    py = spy + k * dpy
                    pz = spz + k * dpz

                    if self._ne_func is not None:
                        ne = self._ne_func.evaluate(px, py, pz)
                    else:
                        ne = self._electron_distribution.density(px, py, pz)
                    if ne <= 0.0:
                        continue

                    if self._te_func is not None:
                        te = self._te_func.evaluate(px, py, pz)
                    else:
                        te = self._electron_distribution.effective_temperature(px, py, pz)
                    if te <= 0.0:
                        continue

                    nhyd = 0.0
                    nhyd_evaluated = False
                    prev_recom_dist = None
                    prev_ni_upper = 0.0
                    tri_power = 0.0

                    for trp_model in self._models:
                        if trp_model._line_rad_dist is prev_recom_dist:
                            ni = prev_ni_upper
                        elif trp_model._line_rad_density_func is not None:
                            ni = trp_model._line_rad_density_func.evaluate(px, py, pz)
                        else:
                            ni = trp_model._line_rad_dist.density(px, py, pz)

                        if trp_model._recom_density_func is not None:
                            ni_upper = trp_model._recom_density_func.evaluate(px, py, pz)
                        else:
                            ni_upper = trp_model._recom_dist.density(px, py, pz)

                        prev_recom_dist = trp_model._recom_dist
                        prev_ni_upper = ni_upper

                        if ni > 0.0 or ni_upper > 0.0:
                            tri_power += trp_model._power_density_with_densities(
                                px, py, pz, ne, te, ni, ni_upper, &nhyd, &nhyd_evaluated
                            )

                    if tri_power > 0.0:
                        if k == 0 or k == intervals:
                            total_power_integral += 0.5 * step * tri_power
                        else:
                            total_power_integral += step * tri_power

            if total_power_integral > 0.0:
                dw = spectrum.max_wavelength - spectrum.min_wavelength
                radiance = RECIP_4_PI * total_power_integral / dw
                bins = spectrum.bins
                spec_ptr = &spectrum.samples_mv[0]
                for i in range(bins):
                    spec_ptr[i] += radiance

            return spectrum

        # =====================================================================
        # FAST PATH 2: Spectral models requiring ne > 0 on axisymmetric MeshKDTree2D
        # =====================================================================
        kd = self._shared_kdtree
        kd_bounds = kd.bounds
        bx0 = kd_bounds.lower.x
        bx1 = kd_bounds.upper.x
        by0 = kd_bounds.lower.y
        by1 = kd_bounds.upper.y
        bx0_sq = bx0 * bx0
        bx1_sq = bx1 * bx1
        a = dpx * dpx + dpy * dpy

        # Ray emission direction in plasma space = local_to_plasma * (-integration_direction)
        if m is not None:
            self._direction.x = -(m.m[0][0] * dx + m.m[0][1] * dy + m.m[0][2] * dz)
            self._direction.y = -(m.m[1][0] * dx + m.m[1][1] * dy + m.m[1][2] * dz)
            self._direction.z = -(m.m[2][0] * dx + m.m[2][1] * dy + m.m[2][2] * dz)
            self._dir_cache_valid = False
        else:
            self._direction.x = -dx
            self._direction.y = -dy
            self._direction.z = -dz
        plasma_dir = self._direction
        sample_pt = self._point

        emission_buf = ray.new_spectrum()
        bins = spectrum.bins
        spec_ptr = &spectrum.samples_mv[0]

        # Warm models on first call so any missing-species RuntimeError is raised immediately
        if not self._models_warmed:
            sample_pt.x = spx
            sample_pt.y = spy
            sample_pt.z = spz
            for model in self._models:
                emission_buf = model.emission(sample_pt, plasma_dir, emission_buf)
            em_ptr = &emission_buf.samples_mv[0]
            w = 0.5 * step
            for i in range(bins):
                spec_ptr[i] += w * em_ptr[i]
                em_ptr[i] = 0.0
            self._models_warmed = True
            k = 1
        else:
            k = 0

        while k <= intervals:
            px = spx + k * dpx
            py = spy + k * dpy
            pz = spz + k * dpz
            r2 = px * px + py * py

            k_next = _advance_outside_global_bounds(
                k, intervals, px, py, pz, r2, dpx, dpy, dpz, a,
                bx0, bx1, by0, by1, bx0_sq, bx1_sq
            )
            if k_next != -1:
                k = k_next
                continue

            r = sqrt(r2)
            if not kd.is_contained_xy(r, pz):
                if kd._in_empty_leaf:
                    k = _advance_from_empty_leaf(
                        k, intervals, px, py, pz, r2, dpx, dpy, dpz, a,
                        kd._empty_min_x, kd._empty_max_x,
                        kd._empty_min_y, kd._empty_max_y
                    )
                else:
                    k += 1
                continue

            sample_pt.x = px
            sample_pt.y = py
            sample_pt.z = pz
            for model in self._models:
                emission_buf = model.emission(sample_pt, plasma_dir, emission_buf)

            em_ptr = &emission_buf.samples_mv[0]
            w = 0.5 * step if (k == 0 or k == intervals) else step
            if bins == 1:
                spec_ptr[0] += w * em_ptr[0]
                em_ptr[0] = 0.0
            else:
                for i in range(bins):
                    spec_ptr[i] += w * em_ptr[i]
                    em_ptr[i] = 0.0
            k += 1

        return spectrum

    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.initializedcheck(False)
    @cython.cdivision(True)
    cpdef Spectrum emission_function(self, Point3D point, Vector3D direction, Spectrum spectrum,
                                     World world, Ray ray, Primitive primitive,
                                     AffineMatrix3D to_local, AffineMatrix3D to_world):

        cdef:
            PlasmaModel model
            TotalRadiatedPower trp_model
            DistributionFunction prev_recom_dist
            AffineMatrix3D m = self._local_to_plasma
            double px, py, pz, dx, dy, dz
            double ne, te, nhyd, ni, ni_upper, prev_ni_upper, total_power_density, radiance, dw
            bint nhyd_evaluated
            int i, bins

        # perform coordinate transform to plasma space if required
        if m is not None:
            px = m.m[0][0] * point.x + m.m[0][1] * point.y + m.m[0][2] * point.z + m.m[0][3]
            py = m.m[1][0] * point.x + m.m[1][1] * point.y + m.m[1][2] * point.z + m.m[1][3]
            pz = m.m[2][0] * point.x + m.m[2][1] * point.y + m.m[2][2] * point.z + m.m[2][3]
        else:
            px = point.x
            py = point.y
            pz = point.z

        if self._all_total_radiated_power:
            if not self._cache_loaded:
                self._populate_cache()

            if self._ne_func is not None:
                ne = self._ne_func.evaluate(px, py, pz)
            else:
                ne = self._electron_distribution.density(px, py, pz)
            if ne <= 0.0:
                return spectrum

            if self._te_func is not None:
                te = self._te_func.evaluate(px, py, pz)
            else:
                te = self._electron_distribution.effective_temperature(px, py, pz)
            if te <= 0.0:
                return spectrum

            nhyd = 0.0
            nhyd_evaluated = False
            total_power_density = 0.0
            prev_recom_dist = None
            prev_ni_upper = 0.0

            for trp_model in self._models:
                if not trp_model._cache_loaded:
                    trp_model._populate_cache()

                if trp_model._line_rad_dist is prev_recom_dist:
                    ni = prev_ni_upper
                elif trp_model._line_rad_density_func is not None:
                    ni = trp_model._line_rad_density_func.evaluate(px, py, pz)
                else:
                    ni = trp_model._line_rad_dist.density(px, py, pz)

                if trp_model._recom_density_func is not None:
                    ni_upper = trp_model._recom_density_func.evaluate(px, py, pz)
                else:
                    ni_upper = trp_model._recom_dist.density(px, py, pz)

                prev_recom_dist = trp_model._recom_dist
                prev_ni_upper = ni_upper

                if ni > 0.0 or ni_upper > 0.0:
                    total_power_density += trp_model._power_density_with_densities(
                        px, py, pz, ne, te, ni, ni_upper, &nhyd, &nhyd_evaluated
                    )

            if total_power_density > 0.0:
                dw = spectrum.max_wavelength - spectrum.min_wavelength
                radiance = RECIP_4_PI * total_power_density / dw
                bins = spectrum.bins
                for i in range(bins):
                    spectrum.samples_mv[i] += radiance

            return spectrum

        if m is not None:
            self._point.x = px
            self._point.y = py
            self._point.z = pz
            point = self._point

            dx = direction.x
            dy = direction.y
            dz = direction.z
            if not self._dir_cache_valid or dx != self._cached_dir_x or dy != self._cached_dir_y or dz != self._cached_dir_z:
                self._cached_dir_x = dx
                self._cached_dir_y = dy
                self._cached_dir_z = dz
                self._direction.x = m.m[0][0] * dx + m.m[0][1] * dy + m.m[0][2] * dz
                self._direction.y = m.m[1][0] * dx + m.m[1][1] * dy + m.m[1][2] * dz
                self._direction.z = m.m[2][0] * dx + m.m[2][1] * dy + m.m[2][2] * dz
                self._dir_cache_valid = True
            direction = self._direction

        # call each model and accumulate spectrum
        for model in self._models:
            spectrum = model.emission(point, direction, spectrum)

        return spectrum

    def integrate_stokes(
        self,
        object stokes,
        World world,
        Ray ray,
        Primitive primitive,
        Point3D start_point,
        Point3D end_point,
        AffineMatrix3D world_to_primitive,
        AffineMatrix3D primitive_to_world,
        Vector3D ref_axis,
    ):
        """Integrate polarized Stokes volume emission along [start_point, end_point]."""
        cdef double length, step, ds, t
        cdef int intervals, k
        cdef Point3D p0, p1, p_w, p_loc
        cdef Vector3D k_fwd_w, k_fwd_loc, d_obs_loc, ref_loc, seg_dir
        cdef AffineMatrix3D w2p
        cdef object s_prev, s_cur, spec_tmp

        if not self._cache_loaded:
            self._populate_cache()

        seg_dir = start_point.vector_to(end_point)
        length = seg_dir.length
        if length <= 0.0:
            return stokes

        step = getattr(self.integrator, "step", 0.01)
        if step <= 0.0:
            step = 0.01
        intervals = max(1, <int> ceil(length / step))
        ds = length / intervals

        # Forward photon direction is opposite to backward ray direction
        k_fwd_w = (-ray.direction).normalise()
        w2p = self._plasma.to_local()
        k_fwd_loc = k_fwd_w.transform(w2p).normalise()
        d_obs_loc = new_vector3d(-k_fwd_loc.x, -k_fwd_loc.y, -k_fwd_loc.z)
        ref_loc = ref_axis.transform(w2p).normalise()

        def _eval_point(Point3D pt_world):
            cdef Point3D pt_l = pt_world.transform(w2p)
            out = stokes.new_stokes_spectrum()
            out.reference_axis = ref_loc
            for model in self._models:
                if hasattr(model, "emission_stokes"):
                    out = model.emission_stokes(pt_l, k_fwd_loc, out, ref_loc)
                else:
                    spec_tmp = ray.new_spectrum()
                    spec_tmp = model.emission(pt_l, d_obs_loc, spec_tmp)
                    out.samples[0, :] += spec_tmp.samples
            return out

        # Trapezoidal integration along the ray segment
        p_w = start_point
        s_prev = _eval_point(p_w)
        for k in range(1, intervals + 1):
            t = (<double> k) / (<double> intervals)
            p_w = new_point3d(
                start_point.x + t * seg_dir.x,
                start_point.y + t * seg_dir.y,
                start_point.z + t * seg_dir.z,
            )
            s_cur = _eval_point(p_w)
            stokes.samples += 0.5 * ds * (s_prev.samples + s_cur.samples)
            s_prev = s_cur

        stokes.reference_axis = ref_axis
        return stokes


