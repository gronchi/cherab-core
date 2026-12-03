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

from libc.math cimport ceil
from raysect.optical cimport World, Primitive, Ray, Spectrum, SpectralFunction, Point3D, Vector3D, AffineMatrix3D, new_point3d, new_vector3d
from raysect.optical.material.emitter cimport InhomogeneousVolumeEmitter
from raysect.optical.material.emitter.inhomogeneous cimport VolumeIntegrator
from cherab.core.beam.model cimport BeamModel


cdef class BeamMaterial(InhomogeneousVolumeEmitter):

    def __init__(self, Beam beam not None, Plasma plasma not None, AtomicData atomic_data not None,
                 list models not None, VolumeIntegrator integrator not None):

        super().__init__(integrator)

        self._beam = beam
        self._plasma = plasma
        self._atomic_data = atomic_data

        # validate
        for model in models:
            if not isinstance(model, BeamModel):
                raise TypeError('Model supplied to BeamMaterial is not a BeamModel.')

        # configure models
        for model in models:
            model.beam = beam
            model.plasma = plasma
            model.atomic_data = atomic_data

        self._models = models

    cpdef Spectrum emission_function(self, Point3D point, Vector3D direction, Spectrum spectrum,
                                     World world, Ray ray, Primitive primitive,
                                     AffineMatrix3D to_local, AffineMatrix3D to_world):

        cdef:
            BeamModel model
            Point3D plasma_point
            Vector3D beam_direction, observation_direction

        beam_direction = self._beam.direction(point.x, point.y, point.z)

        # transform points and directions
        # todo: cache this transform and rebuild if beam or plasma notifies
        beam_to_plasma = self._beam.to(self._plasma)
        plasma_point = point.transform(beam_to_plasma)
        beam_direction = beam_direction.transform(beam_to_plasma)
        observation_direction = direction.transform(beam_to_plasma)

        # call each model and accumulate spectrum
        for model in self._models:
            spectrum = model.emission(point, plasma_point, beam_direction, observation_direction, spectrum)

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
        """Integrate polarized Stokes beam emission (e.g., MSE/BES) along [start_point, end_point]."""
        cdef double length, step, ds, t
        cdef int intervals, k
        cdef Point3D p_w
        cdef Vector3D seg_dir, k_fwd_w, k_fwd_p, d_obs_p, ref_p
        cdef AffineMatrix3D w2b, b2p, w2p
        cdef object s_prev, s_cur, spec_tmp

        seg_dir = start_point.vector_to(end_point)
        length = seg_dir.length
        if length <= 0.0:
            return stokes

        step = getattr(self.integrator, "step", 0.01)
        if step <= 0.0:
            step = 0.01
        intervals = max(1, <int> ceil(length / step))
        ds = length / intervals

        w2b = self._beam.to_local()
        b2p = self._beam.to(self._plasma)
        w2p = self._plasma.to_local()
        k_fwd_w = (-ray.direction).normalise()
        k_fwd_p = k_fwd_w.transform(w2p).normalise()
        d_obs_p = new_vector3d(-k_fwd_p.x, -k_fwd_p.y, -k_fwd_p.z)
        ref_p = ref_axis.transform(w2p).normalise()

        def _eval_point(Point3D pt_world):
            cdef Point3D bp = pt_world.transform(w2b)
            cdef Point3D pp = bp.transform(b2p)
            cdef Vector3D bdir = self._beam.direction(bp.x, bp.y, bp.z).transform(b2p)
            out = stokes.new_stokes_spectrum()
            out.reference_axis = ref_p
            for model in self._models:
                if hasattr(model, "emission_stokes"):
                    out = model.emission_stokes(bp, pp, bdir, k_fwd_p, out, ref_p)
                else:
                    spec_tmp = ray.new_spectrum()
                    spec_tmp = model.emission(bp, pp, bdir, d_obs_p, spec_tmp)
                    out.samples[0, :] += spec_tmp.samples
            return out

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


