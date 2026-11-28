# Copyright 2016-2023 Euratom
# Copyright 2016-2023 United Kingdom Atomic Energy Authority
# Copyright 2016-2023 Centro de Investigaciones Energéticas, Medioambientales y Tecnológicas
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

import unittest

import numpy as np

from raysect.core import Point3D, Vector3D
from raysect.optical import Ray, World

from cherab.core.atomic import AtomicData, LineRadiationPower, ContinuumPower, CXRadiationPower
from cherab.core.atomic import deuterium, hydrogen, nitrogen
from cherab.tools.plasmas.slab import build_constant_slab_plasma
from cherab.core.model import TotalRadiatedPower

from cherab.core.utility import EvAmuToMS, EvToJ


class ConstantLineRadiationPower(LineRadiationPower):
    """
    Constant line radiation power coefficient.
    """

    def __init__(self, value):
        self.value = value

    def evaluate(self, density, temperature):

        return self.value


class ConstantContinuumPower(ContinuumPower):
    """
    Constant continuum power coefficient.
    """

    def __init__(self, value):
        self.value = value

    def evaluate(self, density, temperature):

        return self.value


class ConstantCXRadiationPower(CXRadiationPower):
    """
    Constant charge exchange radiation power coefficient.
    """

    def __init__(self, value):
        self.value = value

    def evaluate(self, density, temperature):

        return self.value


class MockAtomicData(AtomicData):
    """Fake atomic data for test purpose."""

    def line_radiated_power_rate(self, element, charge):

        return ConstantLineRadiationPower(1.e-32)

    def continuum_radiated_power_rate(self, element, charge):

        return ConstantContinuumPower(1.e-33)

    def cx_radiated_power_rate(self, element, charge):

        return ConstantCXRadiationPower(1.e-31)


class TestTotalRadiatedPower(unittest.TestCase):

    def setUp(self):

        self.world = World()

        self.atomic_data = MockAtomicData()

        plasma_species = [(deuterium, 0, 1.e18, 500., Vector3D(0, 0, 0)),
                          (hydrogen, 0, 1.e18, 500., Vector3D(0, 0, 0)),
                          (nitrogen, 6, 5.e18, 1100., Vector3D(0, 0, 0)),
                          (nitrogen, 7, 1.e19, 1100., Vector3D(0, 0, 0))]
        self.plasma = build_constant_slab_plasma(length=1.2, width=1.2, height=1.2,
                                                 electron_density=1e19, electron_temperature=1000.,
                                                 plasma_species=plasma_species)
        self.plasma.parent = self.world
        self.plasma.atomic_data = self.atomic_data

    def test_total_radiated_power(self):

        self.plasma.models = [TotalRadiatedPower(nitrogen, 6)]

        # observing
        origin = Point3D(1.5, 0, 0)
        direction = Vector3D(-1, 0, 0)
        ray = Ray(origin=origin, direction=direction,
                  min_wavelength=500., max_wavelength=550., bins=2)
        radiated_power = ray.trace(self.world).total()

        # validating
        ne = self.plasma.electron_distribution.density(0.5, 0.5, 0.5)
        n_n6 = self.plasma.composition[(nitrogen, 6)].distribution.density(0.5, 0.5, 0.5)
        n_n7 = self.plasma.composition[(nitrogen, 7)].distribution.density(0.5, 0.5, 0.5)
        n_h0 = self.plasma.composition[(hydrogen, 0)].distribution.density(0.5, 0.5, 0.5)
        n_d0 = self.plasma.composition[(deuterium, 0)].distribution.density(0.5, 0.5, 0.5)

        integration_length = 1.2

        plt_rate = self.atomic_data.line_radiated_power_rate(nitrogen, 6).value
        plt_radiance = 0.25 / np.pi * plt_rate * ne * n_n6 * integration_length

        prb_rate = self.atomic_data.continuum_radiated_power_rate(nitrogen, 7).value
        prb_radiance = 0.25 / np.pi * prb_rate * ne * n_n7 * integration_length

        prc_rate = self.atomic_data.cx_radiated_power_rate(nitrogen, 7).value
        prc_radiance = 0.25 / np.pi * prc_rate * (n_h0 + n_d0) * n_n7 * integration_length

        test_radiated_power = plt_radiance + prb_radiance + prc_radiance

        self.assertAlmostEqual(radiated_power / test_radiated_power, 1., delta=1e-8)

    def test_custom_emission_override_in_plasma_material(self):
        """A TotalRadiatedPower subclass overriding emission() must not be bypassed by PlasmaMaterial."""

        class CustomTRP(TotalRadiatedPower):
            def emission(self, point, direction, spectrum):
                for i in range(spectrum.bins):
                    spectrum.samples[i] += 7.0
                return spectrum

        self.plasma.models = [CustomTRP(nitrogen, 6)]
        ray = Ray(min_wavelength=500., max_wavelength=550., bins=1)
        spec = ray.new_spectrum()
        self.plasma.geometry.material.emission_function(
            Point3D(0.5, 0.5, 0.5), Vector3D(1, 0, 0), spec,
            self.world, ray, self.plasma.geometry, None, None
        )
        self.assertEqual(spec.samples[0], 7.0)

    def test_unused_rates_not_evaluated_when_density_is_zero(self):
        """Recombination and CX rates must not be evaluated when recombining species density is zero."""

        class RaisingContinuumPower(ContinuumPower):
            def __init__(self):
                pass

            def evaluate(self, density, temperature):
                raise ValueError("Recombination rate out of domain")

        class RaisingCXRadiationPower(CXRadiationPower):
            def __init__(self):
                pass

            def evaluate(self, density, temperature):
                raise ValueError("CX rate out of domain")

        class SelectiveAtomicData(MockAtomicData):
            def continuum_radiated_power_rate(self, element, charge):
                return RaisingContinuumPower()

            def cx_radiated_power_rate(self, element, charge):
                return RaisingCXRadiationPower()

        plasma_species = [
            (deuterium, 0, 1.e18, 500., Vector3D(0, 0, 0)),
            (hydrogen, 0, 1.e18, 500., Vector3D(0, 0, 0)),
            (nitrogen, 6, 5.e18, 1100., Vector3D(0, 0, 0)),
            (nitrogen, 7, 0.0, 1100., Vector3D(0, 0, 0)),
        ]
        plasma = build_constant_slab_plasma(
            length=1.2, width=1.2, height=1.2,
            electron_density=1e19, electron_temperature=1000.,
            plasma_species=plasma_species
        )
        plasma.parent = self.world
        plasma.atomic_data = SelectiveAtomicData()
        plasma.models = [TotalRadiatedPower(nitrogen, 6)]

        ray = Ray(min_wavelength=500., max_wavelength=550., bins=1)
        spec = ray.new_spectrum()
        plasma.geometry.material.emission_function(
            Point3D(0.5, 0.5, 0.5), Vector3D(1, 0, 0), spec,
            self.world, ray, plasma.geometry, None, None
        )
        expected = (0.25 / np.pi) * 1.e-32 * 1e19 * 5.e18 / 50.0
        self.assertAlmostEqual(spec.samples[0], expected, delta=1e-12)

    def test_failed_rate_evaluation_does_not_poison_cache(self):
        """A rate evaluation raising an exception must not leave the (ne, te) cache falsely valid."""

        class RaisingLineRadiationPower(LineRadiationPower):
            def __init__(self):
                pass

            def evaluate(self, density, temperature):
                raise ValueError("Line rate out of domain")

        class FailingAtomicData(MockAtomicData):
            def line_radiated_power_rate(self, element, charge):
                return RaisingLineRadiationPower()

        self.plasma.atomic_data = FailingAtomicData()
        model = TotalRadiatedPower(nitrogen, 6)
        self.plasma.models = [model]

        ray = Ray(min_wavelength=500., max_wavelength=550., bins=1)
        spec = ray.new_spectrum()
        pt = Point3D(0.5, 0.5, 0.5)
        direction = Vector3D(1, 0, 0)

        with self.assertRaises(ValueError):
            model.emission(pt, direction, spec)

        # Second identical call must also raise ValueError rather than silently returning 0
        with self.assertRaises(ValueError):
            model.emission(pt, direction, spec)

        with self.assertRaises(ValueError):
            self.plasma.geometry.material.emission_function(
                pt, direction, spec, self.world, ray, self.plasma.geometry, None, None
            )


if __name__ == '__main__':
    unittest.main()
