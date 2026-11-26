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

from raysect.optical cimport World, Primitive, Ray, Spectrum, SpectralFunction, Point3D, Vector3D, AffineMatrix3D, new_point3d, new_vector3d
from raysect.optical.material.emitter cimport InhomogeneousVolumeEmitter
from raysect.optical.material.emitter.inhomogeneous cimport VolumeIntegrator
from cherab.core.plasma.model cimport PlasmaModel
from cherab.core.species cimport Species
from cherab.core.model.plasma.total_radiated_power cimport TotalRadiatedPower
from cherab.core.model.plasma.impact_excitation cimport ExcitationLine
from cherab.core.model.plasma.recombination cimport RecombinationLine
from cherab.core.model.plasma.thermal_cx cimport ThermalCXLine
from cherab.core.model.plasma.bremsstrahlung cimport Bremsstrahlung
from cherab.core.utility.constants cimport RECIP_4_PI
cimport cython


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
        self._all_total_radiated_power = len(models) > 0 and all(isinstance(m, TotalRadiatedPower) for m in models)
        self._all_require_ne = len(models) > 0 and all(
            isinstance(m, (TotalRadiatedPower, ExcitationLine, RecombinationLine, ThermalCXLine, Bremsstrahlung))
            for m in models
        )
        self._point = new_point3d(0.0, 0.0, 0.0)
        self._direction = new_vector3d(0.0, 0.0, 1.0)
        self._dir_cache_valid = False
        self._cached_dir_x = 0.0
        self._cached_dir_y = 0.0
        self._cached_dir_z = 0.0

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
            Species hyd_species
            AffineMatrix3D m = self._local_to_plasma
            double px, py, pz, dx, dy, dz
            double ne, te, nhyd, power_density, radiance, dw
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
            for trp_model in self._models:
                if not trp_model._cache_loaded:
                    trp_model._populate_cache()

            ne = self._plasma.get_electron_distribution().density(px, py, pz)
            if ne <= 0.0:
                return spectrum

            te = self._plasma.get_electron_distribution().effective_temperature(px, py, pz)
            if te <= 0.0:
                return spectrum

            nhyd = 0.0
            nhyd_evaluated = False
            dw = spectrum.max_wavelength - spectrum.min_wavelength
            bins = spectrum.bins

            for trp_model in self._models:
                if trp_model._has_prc and not nhyd_evaluated:
                    for hyd_species in trp_model._hydrogen_species:
                        nhyd += hyd_species.distribution.density(px, py, pz)
                    nhyd_evaluated = True

                power_density = trp_model._power_density_at(px, py, pz, ne, te, nhyd)
                if power_density > 0.0:
                    radiance = RECIP_4_PI * power_density / dw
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


