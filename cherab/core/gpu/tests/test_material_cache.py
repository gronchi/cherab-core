"""Regression tests for mutable GPU surface materials (audit #18)."""
import unittest

import numpy as np

from raysect.core import Point3D, Vector3D
from raysect.optical import ConstantSF, InterpolatedSF, Ray, World
from raysect.optical.material import (
    AnisotropicRoughConductor, Dielectric, Lambert, MeasuredMuellerBRDF,
    PolarisedMixture, ThinFilmConductor, UniformSurfaceEmitter,
)
from raysect.optical.observer import SightLine
from raysect.primitive import Box

from cherab.core.gpu import GPUEngine, is_gpu_available
from cherab.core.gpu.scene_compiler import GPUSceneCompiler, surface_materials_state_key, world_topology_key


class CustomEmitter(UniformSurfaceEmitter):
    pass


def enclosed_world(surface):
    world = World()
    Box(Point3D(-3, -3, -3), Point3D(3, 3, 3), parent=world, material=surface)
    return world


class TestMaterialCache(unittest.TestCase):
    def test_material_table_inputs(self):
        n, k = ConstantSF(1.5), ConstantSF(2.5)
        film = ThinFilmConductor(n, k, ConstantSF(1.3))
        rough = AnisotropicRoughConductor(n, k, 0.1, 0.2)
        glass = Dielectric(n, ConstantSF(0.9))
        mixture = PolarisedMixture(n, k)
        for mat, attr, value in [
            (film, "thickness_nm", 45.0),
            (film, "film_extinction", ConstantSF(0.1)),
            (rough, "tangent", Vector3D(0, 1, 0)),
            (rough, "roughness_y", 0.4),
            (glass, "transmission_only", True),
            (Lambert(), "reflectivity", ConstantSF(0.9)),
            (mixture, "specular_fraction", 0.3),
            (mixture, "depolarisation", 0.5),
        ]:
            with self.subTest(attribute=attr):
                before = surface_materials_state_key([mat], 500, 600, 8)
                setattr(mat, attr, value)
                self.assertNotEqual(before, surface_materials_state_key([mat], 500, 600, 8))

    def test_measured_table_in_place(self):
        data = np.tile(np.eye(4), (1, 2, 2, 1, 1))
        mat = MeasuredMuellerBRDF([550], [0, 1], [0, 1], data)
        before = surface_materials_state_key([mat], 500, 600, 8)
        mat.mueller_table[0, 1, 1] *= 0.5
        after = surface_materials_state_key([mat], 500, 600, 8)
        self.assertNotEqual(before, after)
        mat.theta_i[1] = 0.8
        self.assertNotEqual(after, surface_materials_state_key([mat], 500, 600, 8))

    def test_placeholder_material_has_roughness(self):
        scene = GPUSceneCompiler().compile_geometry(World())
        self.assertEqual(scene.mat_types.shape, scene.mat_roughness.shape)
        np.testing.assert_array_equal(scene.mat_roughness, [0.0])

    def test_geometry_baked_roughness(self):
        mat = AnisotropicRoughConductor(ConstantSF(1.5), ConstantSF(2.5), 0.1, 0.2)
        world = enclosed_world(mat)
        before = world_topology_key(world)
        mat.roughness_y = 0.4
        self.assertEqual(before, world_topology_key(world))
        mat.roughness_x = 0.3
        self.assertNotEqual(before, world_topology_key(world))

    @unittest.skipUnless(is_gpu_available(), "Requires Metal or CUDA")
    def test_stokes_edit_matches_cold_render(self):
        for kind in ("standard", "subclass", "mixture"):
            with self.subTest(kind=kind):
                cls = CustomEmitter if kind == "subclass" else UniformSurfaceEmitter
                surface = cls(ConstantSF(1.0))
                world = enclosed_world(surface)
                if kind == "mixture":
                    surface = PolarisedMixture(ConstantSF(1.5), ConstantSF(2.5),
                                               specular_fraction=0.0, diffuse_albedo=0.2)
                    Box(Point3D(-0.5, -0.5, 0.5), Point3D(0.5, 0.5, 1.5),
                        parent=world, material=surface)
                observer = SightLine(parent=world, quiet=True)
                observer.spectral_bins = 4
                engine = GPUEngine(fallback=False, seed=1)

                def render():
                    engine._pass_counter = 0
                    return engine.observe_stokes(observer, samples=1024, max_depth=3).mean.copy()

                initial = render()
                self.assertGreater(initial.max(), 0)
                if kind == "mixture":
                    surface.diffuse_albedo = 0.6
                else:
                    surface.scale = 3.0
                edited = render()
                engine.clear_cache()
                np.testing.assert_allclose(edited, render(), atol=1e-6)
                np.testing.assert_allclose(edited, 3 * initial, rtol=0.01, atol=1e-6)

    @unittest.skipUnless(is_gpu_available(), "Requires Metal or CUDA")
    def test_independent_spectral_windows(self):
        surface = CustomEmitter(ConstantSF(1.0))
        world = enclosed_world(surface)
        engine = GPUEngine(fallback=False)

        def prepare(start):
            ray = Ray(Point3D(), Vector3D(0, 0, 1), start, start + 20, 16)
            return engine._prepare_scene_and_spectral(world, ray, allow_optical=True)

        handle, visible = prepare(500)
        _, infrared = prepare(800)
        surface.emission_spectrum = InterpolatedSF(
            np.array([300., 800., 810., 820., 900.]), np.array([1., 1., 3., 1., 1.])
        )
        self.assertIs(prepare(500)[1], visible)
        reused, edited = prepare(800)
        self.assertIs(reused, handle)
        self.assertIsNot(edited, infrared)
        self.assertGreater(edited.nk_table.max(), infrared.nk_table.max())
        self.assertIs(prepare(800)[1], edited)

    @unittest.skipUnless(is_gpu_available(), "Requires Metal or CUDA")
    def test_optical_and_channel_tables(self):
        engine = GPUEngine(fallback=False)
        surface = CustomEmitter(ConstantSF(1.0))
        world = enclosed_world(surface)

        def optical():
            mono = engine._prepare_scene_for_optical(world, 450, 650)[2]
            multi = engine._prepare_scene_for_optical_spectrum(
                world, 450, 650, 4, 1.0, np.ones((4, 4), np.float32)
            )[2]
            return mono.mat_params[0, 0], multi.mat_spec_params[0, :, 0]

        for scale in (1.0, 3.0):
            surface.scale = scale
            mono, multi = optical()
            self.assertEqual(mono, scale)
            np.testing.assert_allclose(multi, scale)

        wall = Lambert()
        world = enclosed_world(wall)
        ray = Ray(Point3D(), Vector3D(0, 0, 1), 450, 650, 4)
        weights = np.ones(4)
        for reflectivity in (0.2, 0.7):
            wall.reflectivity = ConstantSF(reflectivity)
            _, data = engine._prepare_scene_and_channels(world, ray, [weights], (weights.tobytes(),))
            np.testing.assert_allclose(data.nk_table[:, 0], reflectivity)
