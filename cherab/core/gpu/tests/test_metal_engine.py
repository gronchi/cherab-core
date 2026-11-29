import os
import unittest
import warnings

import numpy as np

from raysect.core import Point3D, Vector3D, translate, rotate, rotate_basis
from raysect.core.math.function.float.function2d.autowrap import PythonFunction2D
from raysect.core.math.function.float.function2d.interpolate import Discrete2DMesh
from raysect.core.math.function.float.function2d.interpolate.common import MeshKDTree2D
from raysect.optical import ConstantSF, InterpolatedSF, World
from raysect.optical.material import AbsorbingSurface, Conductor, Lambert, RoughConductor
from raysect.optical.observer import (
    FibreOptic,
    PinholeCamera,
    PowerPipeline0D,
    PowerPipeline2D,
    RadiancePipeline0D,
    RadiancePipeline2D,
    SightLine,
    SpectralPowerPipeline0D,
    SpectralRadiancePipeline0D,
)
from raysect.primitive import Cylinder, Mesh, Sphere

from cherab.core import Maxwellian, Plasma, Species
from cherab.core.atomic import (
    AtomicData,
    ContinuumPower,
    CXRadiationPower,
    ImpactExcitationPEC,
    Line,
    LineRadiationPower,
    MaxwellianFreeFreeGauntFactor,
    deuterium,
)
from cherab.core.gpu import (
    CUDAEngine,
    GPUEngine,
    MetalEngine,
    UnsupportedGPUSceneError,
    cuda_device_info,
    gpu_device_info,
    is_cuda_available,
    is_gpu_available,
    is_metal_available,
    metal_device_info,
)
from cherab.core.math.mappers import AxisymmetricMapper, VectorAxisymmetricMapper
from cherab.core.model import Bremsstrahlung, ExcitationLine, TotalRadiatedPower, ZeemanTriplet
from cherab.tools.spectroscopy import Polychromator, Spectrometer, TrapezoidalFilter


class _PiecewiseMesh2D(PythonFunction2D):
    """Minimal piecewise-constant 2D mesh Function2D sharing a MeshKDTree2D."""

    def __init__(self, kdtree, verts, tris, tri_values):
        self._kdtree = kdtree
        self._mesh = Discrete2DMesh(verts, tris, np.asarray(tri_values, dtype=np.float64), limit=False, default_value=0.0)
        super().__init__(self._mesh)

    @property
    def _mesh_kdtree(self):
        return self._kdtree

    @property
    def _zero_outside_kdtree(self):
        return True

    @property
    def _is_piecewise_constant_on_kdtree(self):
        return True


class _ConstRate(LineRadiationPower):
    def __init__(self, val):
        self.val = val

    def evaluate(self, density, temperature):
        return self.val


class _ConstPrb(ContinuumPower):
    def __init__(self, val):
        self.val = val

    def evaluate(self, density, temperature):
        return self.val


class _ConstPrc(CXRadiationPower):
    def __init__(self, val):
        self.val = val

    def evaluate(self, density, temperature):
        return self.val


class _ConstPec(ImpactExcitationPEC):
    def __init__(self, val):
        self.val = val

    def evaluate(self, density, temperature):
        return self.val


class _MockAtomicData(AtomicData):
    def line_radiated_power_rate(self, element, charge):
        return _ConstRate(1e-31)

    def continuum_radiated_power_rate(self, element, charge):
        return _ConstPrb(1e-32)

    def cx_radiated_power_rate(self, element, charge):
        return _ConstPrc(0.0)

    def impact_excitation_pec(self, ion, charge, transition):
        if transition == (3, 2):
            return _ConstPec(5e-16)
        return _ConstPec(1.5e-16)

    def wavelength(self, ion, charge, transition):
        if transition == (3, 2):
            return 656.1
        return 486.0

    def free_free_gaunt_factor(self):
        return MaxwellianFreeFreeGauntFactor()


def _make_box_mesh(half_extent=3.0, material=None, parent=None):
    """Create a closed axis-aligned cube Mesh centered at the origin."""
    h = float(half_extent)
    verts = np.array(
        [
            [-h, -h, -h],
            [+h, -h, -h],
            [+h, +h, -h],
            [-h, +h, -h],
            [-h, -h, +h],
            [+h, -h, +h],
            [+h, +h, +h],
            [-h, +h, +h],
        ],
        dtype=np.float64,
    )
    tris = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int32,
    )
    return Mesh(verts, tris, smoothing=False, material=material, parent=parent)


def _build_axisymmetric_test_plasma(world, ne_val=1e19, ni_val=1e19):
    """Create a simple piecewise-constant axisymmetric torus plasma on a shared MeshKDTree2D."""
    # Single quad in (R, Z): R in [0.8, 1.4], Z in [-0.4, 0.4] split into 2 triangles
    verts = np.array([[0.8, -0.4], [1.4, -0.4], [1.4, 0.4], [0.8, 0.4]], dtype=np.float64)
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    kd = MeshKDTree2D(verts, tris)
    ne_2d = _PiecewiseMesh2D(kd, verts, tris, [ne_val, ne_val * 2.0])
    te_2d = _PiecewiseMesh2D(kd, verts, tris, [50.0, 50.0])
    ni_2d = _PiecewiseMesh2D(kd, verts, tris, [ni_val, ni_val])

    plasma = Plasma(parent=world)
    plasma.atomic_data = _MockAtomicData()
    plasma.geometry = Cylinder(radius=1.6, height=1.2)
    plasma.geometry_transform = translate(0.0, 0.0, -0.6)
    plasma.integrator.step = 0.005
    plasma.integrator.min_samples = 5

    zero_v = Vector3D(0.0, 0.0, 0.0)
    plasma.electron_distribution = Maxwellian(
        AxisymmetricMapper(ne_2d), AxisymmetricMapper(te_2d), zero_v, 9.1093837e-31
    )
    d0_dist = Maxwellian(
        AxisymmetricMapper(ni_2d), AxisymmetricMapper(te_2d), zero_v, 3.3435837e-27
    )
    d1_dist = Maxwellian(
        AxisymmetricMapper(ne_2d), AxisymmetricMapper(te_2d), zero_v, 3.3435837e-27
    )
    plasma.composition = [Species(deuterium, 0, d0_dist), Species(deuterium, 1, d1_dist)]
    plasma.models = [TotalRadiatedPower(deuterium, 0)]
    return plasma, kd


class TestMetalEngine(unittest.TestCase):
    def test_device_info_contract(self):
        info = metal_device_info()
        if is_metal_available():
            self.assertIsInstance(info, dict)
            self.assertTrue(info["supports_raytracing"])
            self.assertIn("name", info)
        else:
            self.assertTrue(info is None or not info.get("supports_raytracing", False))

        cinfo = cuda_device_info()
        if is_cuda_available():
            self.assertIsInstance(cinfo, dict)
            self.assertTrue(cinfo["supports_raytracing"])
            self.assertIn("name", cinfo)
            self.assertEqual(cinfo.get("backend"), "cuda")
        else:
            self.assertIsNone(cinfo)

        ginfo = gpu_device_info()
        if is_gpu_available():
            self.assertIsInstance(ginfo, dict)
            self.assertTrue(ginfo["supports_raytracing"])
        else:
            self.assertIsNone(ginfo)

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_axisymmetric_plasma_absorbing_box_matches_cpu(self):
        world = World()
        _make_box_mesh(half_extent=3.5, material=AbsorbingSurface(), parent=world)
        _build_axisymmetric_test_plasma(world)

        tf = translate(2.5, 0.0, 0.0) * rotate_basis(Vector3D(-1, 0, 0), Vector3D(0, 0, 1))

        cpu_pipe = PowerPipeline2D(display_progress=False)
        cpu_cam = PinholeCamera((32, 32), fov=60, parent=world, pipelines=[cpu_pipe], transform=tf)
        cpu_cam.spectral_bins = 1
        cpu_cam.pixel_samples = 64
        cpu_cam.quiet = True
        cpu_cam.observe()

        gpu_pipe = PowerPipeline2D(display_progress=False)
        gpu_cam = PinholeCamera((32, 32), fov=60, parent=world, pipelines=[gpu_pipe], transform=tf)
        gpu_cam.spectral_bins = 1
        gpu_cam.pixel_samples = 64
        gpu_cam.quiet = True
        gpu_cam.render_engine = GPUEngine(fallback=False, seed=12345)
        gpu_cam.observe()

        cpu_m = cpu_pipe.frame.mean
        gpu_m = gpu_pipe.frame.mean
        self.assertGreater(cpu_m.sum(), 0.0)
        rel_diff = abs(gpu_m.sum() - cpu_m.sum()) / cpu_m.sum()
        corr = float(np.corrcoef(cpu_m.ravel(), gpu_m.ravel())[0, 1])
        self.assertLess(rel_diff, 0.02)
        self.assertGreater(corr, 0.999)

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_reflective_materials_match_cpu(self):
        materials = [
            RoughConductor(ConstantSF(3.5), ConstantSF(2.8), 0.15),
            Conductor(ConstantSF(3.5), ConstantSF(2.8)),
            Lambert(ConstantSF(0.5)),
        ]
        tf = translate(2.5, 0.0, 0.0) * rotate_basis(Vector3D(-1, 0, 0), Vector3D(0, 0, 1))

        for mat in materials:
            with self.subTest(material=type(mat).__name__):
                world = World()
                _make_box_mesh(half_extent=3.5, material=mat, parent=world)
                _build_axisymmetric_test_plasma(world)

                cpu_pipe = PowerPipeline2D(display_progress=False)
                cpu_cam = PinholeCamera((24, 24), fov=60, parent=world, pipelines=[cpu_pipe], transform=tf)
                cpu_cam.spectral_bins = 1
                cpu_cam.pixel_samples = 128
                cpu_cam.quiet = True
                cpu_cam.observe()

                gpu_pipe = PowerPipeline2D(display_progress=False)
                gpu_cam = PinholeCamera((24, 24), fov=60, parent=world, pipelines=[gpu_pipe], transform=tf)
                gpu_cam.spectral_bins = 1
                gpu_cam.pixel_samples = 128
                gpu_cam.quiet = True
                gpu_cam.render_engine = GPUEngine(fallback=False, seed=77)
                gpu_cam.observe()

                cpu_m = cpu_pipe.frame.mean
                gpu_m = gpu_pipe.frame.mean
                rel_diff = abs(gpu_m.sum() - cpu_m.sum()) / cpu_m.sum()
                corr = float(np.corrcoef(cpu_m.ravel(), gpu_m.ravel())[0, 1])
                self.assertLess(rel_diff, 0.03)
                self.assertGreater(corr, 0.995)

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_batch_spp_and_plasma_update(self):
        world = World()
        _make_box_mesh(half_extent=3.5, material=AbsorbingSurface(), parent=world)
        plasma, kd = _build_axisymmetric_test_plasma(world, ne_val=1e19)
        tf = translate(2.5, 0.0, 0.0) * rotate_basis(Vector3D(-1, 0, 0), Vector3D(0, 0, 1))

        engine = GPUEngine(batch_spp=16, fallback=False, seed=99)
        p1 = PowerPipeline2D(display_progress=False)
        cam = PinholeCamera((16, 16), fov=60, parent=world, pipelines=[p1], transform=tf)
        cam.spectral_bins = 1
        cam.pixel_samples = 48
        cam.quiet = True
        cam.render_engine = engine
        cam.observe()
        sum1 = p1.frame.mean.sum()

        # Double electron density -> radiated power should double on cached scene
        verts = np.array([[0.8, -0.4], [1.4, -0.4], [1.4, 0.4], [0.8, 0.4]], dtype=np.float64)
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        ne_2d = _PiecewiseMesh2D(kd, verts, tris, [2e19, 4e19])
        te_2d = _PiecewiseMesh2D(kd, verts, tris, [50.0, 50.0])
        plasma.electron_distribution = Maxwellian(
            AxisymmetricMapper(ne_2d), AxisymmetricMapper(te_2d), Vector3D(0, 0, 0), 9.1093837e-31
        )

        p2 = PowerPipeline2D(display_progress=False)
        cam.pipelines = [p2]
        cam.observe()
        sum2 = p2.frame.mean.sum()

        self.assertAlmostEqual(sum2 / sum1, 2.0, delta=0.05)

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_multi_bin_spectral_matches_cpu(self):
        world = World()
        mat = RoughConductor(ConstantSF(3.5), ConstantSF(2.8), 0.15)
        _make_box_mesh(half_extent=3.5, material=mat, parent=world)
        _build_axisymmetric_test_plasma(world)
        tf = translate(2.5, 0.0, 0.0) * rotate_basis(Vector3D(-1, 0, 0), Vector3D(0, 0, 1))

        cpu_pipe = PowerPipeline2D(display_progress=False)
        cpu_cam = PinholeCamera((16, 16), fov=60, parent=world, pipelines=[cpu_pipe], transform=tf)
        cpu_cam.spectral_bins = 4
        cpu_cam.pixel_samples = 64
        cpu_cam.quiet = True
        cpu_cam.observe()

        gpu_pipe = PowerPipeline2D(display_progress=False)
        gpu_cam = PinholeCamera((16, 16), fov=60, parent=world, pipelines=[gpu_pipe], transform=tf)
        gpu_cam.spectral_bins = 4
        gpu_cam.pixel_samples = 64
        gpu_cam.quiet = True
        gpu_cam.render_engine = GPUEngine(fallback=False, seed=314)
        gpu_cam.observe()

        cpu_m = cpu_pipe.frame.mean
        gpu_m = gpu_pipe.frame.mean
        rel_diff = abs(gpu_m.sum() - cpu_m.sum()) / cpu_m.sum()
        corr = float(np.corrcoef(cpu_m.ravel(), gpu_m.ravel())[0, 1])
        self.assertLess(rel_diff, 0.03)
        self.assertGreater(corr, 0.995)

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_polychromator_fibreoptic_line_and_bremsstrahlung_matches_cpu(self):
        world = World()
        # Smooth wavelength-dependent conductor (varies gently across 3 nm filters)
        wl_grid = np.array([400.0, 500.0, 600.0, 700.0])
        n_sf = InterpolatedSF(wl_grid, np.array([3.2, 3.4, 3.6, 3.8]))
        k_sf = InterpolatedSF(wl_grid, np.array([2.5, 2.7, 2.9, 3.1]))
        _make_box_mesh(half_extent=3.5, material=RoughConductor(n_sf, k_sf, 0.15), parent=world)

        plasma, _kd = _build_axisymmetric_test_plasma(world, ne_val=1e19, ni_val=1e19)
        d_alpha = Line(deuterium, 0, (3, 2))
        d_beta = Line(deuterium, 0, (4, 2))
        plasma.models = [
            ExcitationLine(d_alpha),
            ExcitationLine(d_beta),
            Bremsstrahlung(),
        ]

        f_da = TrapezoidalFilter(656.1, window=4.0, flat_top=3.0, name="D-alpha")
        f_db = TrapezoidalFilter(486.0, window=4.0, flat_top=3.0, name="D-beta")
        f_cont = TrapezoidalFilter(540.0, window=4.0, flat_top=3.0, name="Continuum")
        poly = Polychromator([f_da, f_db, f_cont], min_bins_per_window=4, name="TestPoly")
        self.assertGreater(poly.spectral_bins, 100)  # ~175 bins!

        tf = translate(2.5, 0.0, 0.0) * rotate_basis(Vector3D(-1, 0, 0), Vector3D(0, 0, 1))

        cpu_pipes = poly.create_pipelines()
        cpu_fibre = FibreOptic(
            pipelines=cpu_pipes, acceptance_angle=15.0, radius=0.002,
            parent=world, transform=tf, pixel_samples=800, quiet=True,
        )
        cpu_fibre.min_wavelength = poly.min_wavelength
        cpu_fibre.max_wavelength = poly.max_wavelength
        cpu_fibre.spectral_bins = poly.spectral_bins
        cpu_fibre.observe()

        gpu_pipes = poly.create_pipelines()
        gpu_fibre = FibreOptic(
            pipelines=gpu_pipes, acceptance_angle=15.0, radius=0.002,
            parent=world, transform=tf, pixel_samples=4000, quiet=True,
        )
        gpu_fibre.min_wavelength = poly.min_wavelength
        gpu_fibre.max_wavelength = poly.max_wavelength
        gpu_fibre.spectral_bins = poly.spectral_bins
        gpu_fibre.render_engine = GPUEngine(fallback=False, seed=2026)
        gpu_fibre.observe()

        for cp, gp in zip(cpu_pipes, gpu_pipes):
            self.assertGreater(cp.value.mean, 0.0)
            rel_diff = abs(gp.value.mean - cp.value.mean) / cp.value.mean
            se = (cp.value.error() ** 2 + gp.value.error() ** 2) ** 0.5
            z = abs(gp.value.mean - cp.value.mean) / max(se, 1e-30)
            self.assertTrue(
                rel_diff < 0.05 or z < 3.5,
                f"Channel {cp.name}: GPU={gp.value.mean} vs CPU={cp.value.mean} (rel={rel_diff:.3f}, z={z:.2f})",
            )

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_sightline_power_and_radiance_pipelines_match_cpu(self):
        world = World()
        _make_box_mesh(half_extent=3.5, material=Lambert(ConstantSF(0.4)), parent=world)
        plasma, _kd = _build_axisymmetric_test_plasma(world)
        d_alpha = Line(deuterium, 0, (3, 2))
        plasma.models = [ExcitationLine(d_alpha), Bremsstrahlung()]

        filt = TrapezoidalFilter(656.1, window=4.0, flat_top=3.0, name="D-alpha")
        tf = translate(2.5, 0.0, 0.0) * rotate_basis(Vector3D(-1, 0, 0), Vector3D(0, 0, 1))

        cpu_p, cpu_r = PowerPipeline0D(filter=filt), RadiancePipeline0D(filter=filt)
        cpu_los = SightLine(
            sensitivity=0.25, pipelines=[cpu_p, cpu_r], parent=world, transform=tf,
            min_wavelength=650.0, max_wavelength=662.0, spectral_bins=120,
            pixel_samples=800, quiet=True,
        )
        cpu_los.observe()

        gpu_p, gpu_r = PowerPipeline0D(filter=filt), RadiancePipeline0D(filter=filt)
        gpu_los = SightLine(
            sensitivity=0.25, pipelines=[gpu_p, gpu_r], parent=world, transform=tf,
            min_wavelength=650.0, max_wavelength=662.0, spectral_bins=120,
            pixel_samples=4000, quiet=True,
        )
        gpu_los.render_engine = GPUEngine(fallback=False, seed=888)
        gpu_los.observe()

        self.assertGreater(cpu_r.value.mean, 0.0)
        self.assertAlmostEqual(gpu_p.value.mean / gpu_r.value.mean, 0.25, places=5)
        self.assertLess(abs(gpu_r.value.mean - cpu_r.value.mean) / cpu_r.value.mean, 0.04)
        self.assertLess(abs(gpu_p.value.mean - cpu_p.value.mean) / cpu_p.value.mean, 0.04)

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_pinhole_multifilter_radiance_and_line_emission_matches_cpu(self):
        world = World()
        _make_box_mesh(half_extent=3.5, material=RoughConductor(ConstantSF(3.5), ConstantSF(2.8), 0.15), parent=world)
        plasma, _kd = _build_axisymmetric_test_plasma(world)
        d_alpha = Line(deuterium, 0, (3, 2))
        plasma.models = [ExcitationLine(d_alpha), Bremsstrahlung()]

        f_da = TrapezoidalFilter(656.1, window=4.0, flat_top=3.0, name="D-alpha")
        f_cont = TrapezoidalFilter(645.0, window=4.0, flat_top=3.0, name="Continuum")
        tf = translate(2.5, 0.0, 0.0) * rotate_basis(Vector3D(-1, 0, 0), Vector3D(0, 0, 1))

        cpu_p1 = RadiancePipeline2D(filter=f_da, display_progress=False)
        cpu_p2 = RadiancePipeline2D(filter=f_cont, display_progress=False)
        cpu_cam = PinholeCamera((16, 16), fov=60, parent=world, pipelines=[cpu_p1, cpu_p2], transform=tf)
        cpu_cam.min_wavelength = 640.0
        cpu_cam.max_wavelength = 662.0
        cpu_cam.spectral_bins = 110
        cpu_cam.pixel_samples = 64
        cpu_cam.quiet = True
        cpu_cam.observe()

        gpu_p1 = RadiancePipeline2D(filter=f_da, display_progress=False)
        gpu_p2 = RadiancePipeline2D(filter=f_cont, display_progress=False)
        gpu_cam = PinholeCamera((16, 16), fov=60, parent=world, pipelines=[gpu_p1, gpu_p2], transform=tf)
        gpu_cam.min_wavelength = 640.0
        gpu_cam.max_wavelength = 662.0
        gpu_cam.spectral_bins = 110
        gpu_cam.pixel_samples = 64
        gpu_cam.quiet = True
        gpu_cam.render_engine = GPUEngine(fallback=False, seed=555)
        gpu_cam.observe()

        for cp, gp in ((cpu_p1, gpu_p1), (cpu_p2, gpu_p2)):
            cm, gm = cp.frame.mean, gp.frame.mean
            self.assertGreater(cm.sum(), 0.0)
            self.assertLess(abs(gm.sum() - cm.sum()) / cm.sum(), 0.03)
            self.assertGreater(float(np.corrcoef(cm.ravel(), gm.ravel())[0, 1]), 0.995)

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_doppler_narrow_filter_upgrades_to_gpu_spectral_and_matches_cpu(self):
        world = World()
        _make_box_mesh(half_extent=3.5, material=AbsorbingSurface(), parent=world)
        verts = np.array([[0.8, -0.4], [1.4, -0.4], [1.4, 0.4], [0.8, 0.4]], dtype=np.float64)
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        kd = MeshKDTree2D(verts, tris)
        ne_2d = _PiecewiseMesh2D(kd, verts, tris, [1e19, 1e19])
        te_2d = _PiecewiseMesh2D(kd, verts, tris, [50.0, 50.0])

        plasma = Plasma(parent=world)
        plasma.atomic_data = _MockAtomicData()
        plasma.geometry = Cylinder(radius=1.6, height=1.2)
        plasma.geometry_transform = translate(0.0, 0.0, -0.6)
        plasma.integrator.step = 0.005

        fast_v = Vector3D(5e5, 0.0, 0.0)  # Large bulk velocity -> ~1.1 nm Doppler shift
        plasma.electron_distribution = Maxwellian(
            AxisymmetricMapper(ne_2d), AxisymmetricMapper(te_2d), fast_v, 9.1093837e-31
        )
        d0_dist = Maxwellian(
            AxisymmetricMapper(ne_2d), AxisymmetricMapper(te_2d), fast_v, 3.3435837e-27
        )
        plasma.composition = [Species(deuterium, 0, d0_dist)]
        plasma.models = [ExcitationLine(Line(deuterium, 0, (3, 2)))]

        # Narrow 0.6 nm filter centered at the Doppler blue-shifted wavelength (~655.0 nm)!
        shifted_f = TrapezoidalFilter(655.0, window=0.6, flat_top=0.4, name="DopplerShifted")
        tf = translate(2.5, 0.0, 0.0) * rotate_basis(Vector3D(-1, 0, 0), Vector3D(0, 0, 1))

        cpu_p = RadiancePipeline0D(filter=shifted_f)
        cpu_los = SightLine(
            pipelines=[cpu_p], parent=world, transform=tf,
            min_wavelength=654.0, max_wavelength=659.0, spectral_bins=250,
            pixel_samples=50, quiet=True,
        )
        cpu_los.observe()

        gpu_p = RadiancePipeline0D(filter=shifted_f)
        gpu_los = SightLine(
            pipelines=[gpu_p], parent=world, transform=tf,
            min_wavelength=654.0, max_wavelength=659.0, spectral_bins=250,
            pixel_samples=50, quiet=True,
        )
        gpu_los.render_engine = GPUEngine(fallback=False, seed=42)
        gpu_los.observe()

        self.assertGreater(cpu_p.value.mean, 0.0)
        rel_diff = abs(gpu_p.value.mean - cpu_p.value.mean) / cpu_p.value.mean
        self.assertLess(rel_diff, 0.02, f"GPU={gpu_p.value.mean} vs CPU={cpu_p.value.mean}")

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_spectrometer_doppler_gaussian_and_continuum_matches_cpu(self):
        world = World()
        wl_grid = np.array([650.0, 660.0])
        n_sf = InterpolatedSF(wl_grid, np.array([3.4, 3.6]))
        k_sf = InterpolatedSF(wl_grid, np.array([2.7, 2.9]))
        _make_box_mesh(half_extent=3.5, material=RoughConductor(n_sf, k_sf, 0.15), parent=world)

        verts = np.array([[0.8, -0.4], [1.4, -0.4], [1.4, 0.4], [0.8, 0.4]], dtype=np.float64)
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        kd = MeshKDTree2D(verts, tris)
        ne_2d = _PiecewiseMesh2D(kd, verts, tris, [1e19, 1.5e19])
        te_2d = _PiecewiseMesh2D(kd, verts, tris, [80.0, 80.0])

        # Axisymmetric toroidal rotation v_phi = 3e5 m/s -> strong Doppler shift on tangential view!
        toroidal_v = VectorAxisymmetricMapper(lambda r, z: Vector3D(0.0, 3e5, 0.0))

        plasma = Plasma(parent=world)
        plasma.atomic_data = _MockAtomicData()
        plasma.geometry = Cylinder(radius=1.6, height=1.2)
        plasma.geometry_transform = translate(0.0, 0.0, -0.6)
        plasma.integrator.step = 0.005

        plasma.electron_distribution = Maxwellian(
            AxisymmetricMapper(ne_2d), AxisymmetricMapper(te_2d), toroidal_v, 9.1093837e-31
        )
        d0_dist = Maxwellian(
            AxisymmetricMapper(ne_2d), AxisymmetricMapper(te_2d), toroidal_v, 3.3435837e-27
        )
        d1_dist = Maxwellian(
            AxisymmetricMapper(ne_2d), AxisymmetricMapper(te_2d), toroidal_v, 3.3435837e-27
        )
        plasma.composition = [Species(deuterium, 0, d0_dist), Species(deuterium, 1, d1_dist)]
        plasma.models = [ExcitationLine(Line(deuterium, 0, (3, 2))), Bremsstrahlung()]

        # Tangential Spectrometer view (500 bins across 654.0 - 658.5 nm)
        spec_edges = np.linspace(654.0, 658.5, 501)
        spectrometer = Spectrometer((spec_edges,), min_bins_per_pixel=1, name="TangentialSpec")
        tf = translate(2.5, -1.0, 0.0) * rotate_basis(Vector3D(-1.0, 0.55, 0.0), Vector3D(0, 0, 1))

        cpu_pipes = spectrometer.create_pipelines()
        cpu_pipes[0].display_progress = False
        cpu_fibre = FibreOptic(
            pipelines=cpu_pipes, acceptance_angle=5.0, radius=0.002,
            parent=world, transform=tf, pixel_samples=400, quiet=True,
        )
        cpu_fibre.min_wavelength = spectrometer.min_wavelength
        cpu_fibre.max_wavelength = spectrometer.max_wavelength
        cpu_fibre.spectral_bins = spectrometer.spectral_bins
        cpu_fibre.observe()

        gpu_r = SpectralRadiancePipeline0D(display_progress=False)
        gpu_p = SpectralPowerPipeline0D(display_progress=False)
        gpu_fibre = FibreOptic(
            pipelines=[gpu_r, gpu_p], acceptance_angle=5.0, radius=0.002,
            parent=world, transform=tf, pixel_samples=2000, quiet=True,
        )
        gpu_fibre.min_wavelength = spectrometer.min_wavelength
        gpu_fibre.max_wavelength = spectrometer.max_wavelength
        gpu_fibre.spectral_bins = spectrometer.spectral_bins
        gpu_fibre.render_engine = GPUEngine(fallback=False, seed=101)
        gpu_fibre.observe()

        cpu_spec = cpu_pipes[0].samples.mean
        gpu_spec = gpu_r.samples.mean
        gpu_pow = gpu_p.samples.mean

        self.assertGreater(cpu_spec.max(), 0.0)
        # Peak bin (Doppler-shifted!) must match within <= 1 bin
        self.assertLessEqual(abs(int(np.argmax(gpu_spec)) - int(np.argmax(cpu_spec))), 1)
        # Integrated spectrum and shape must closely match CPU
        rel_int = abs(gpu_spec.sum() - cpu_spec.sum()) / cpu_spec.sum()
        corr = float(np.corrcoef(cpu_spec, gpu_spec)[0, 1])
        self.assertLess(rel_int, 0.04)
        self.assertGreater(corr, 0.995)
        # Verify SpectralPower / SpectralRadiance == fibre.sensitivity
        np.testing.assert_allclose(gpu_pow, gpu_spec * gpu_fibre.sensitivity, rtol=1e-5)

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_spectrometer_zeeman_triplet_matches_cpu(self):
        for pol in ("no", "pi", "sigma"):
            with self.subTest(polarisation=pol):
                world = World()
                _make_box_mesh(half_extent=3.5, material=AbsorbingSurface(), parent=world)
                plasma, _kd = _build_axisymmetric_test_plasma(world)
                plasma.b_field = Vector3D(0.0, 12.0, 0.0)  # 12 T strong Zeeman splitting!
                plasma.models = [
                    ExcitationLine(
                        Line(deuterium, 0, (3, 2)),
                        lineshape=ZeemanTriplet,
                        lineshape_kwargs={"polarisation": pol},
                    )
                ]

                tf = translate(2.5, 0.0, 0.0) * rotate_basis(Vector3D(-1, 0, 0), Vector3D(0, 0, 1))
                cpu_pipe = SpectralRadiancePipeline0D(display_progress=False)
                cpu_los = SightLine(
                    pipelines=[cpu_pipe], parent=world, transform=tf,
                    min_wavelength=654.5, max_wavelength=657.7, spectral_bins=400,
                    pixel_samples=10, quiet=True,
                )
                cpu_los.observe()

                gpu_pipe = SpectralRadiancePipeline0D(display_progress=False)
                gpu_los = SightLine(
                    pipelines=[gpu_pipe], parent=world, transform=tf,
                    min_wavelength=654.5, max_wavelength=657.7, spectral_bins=400,
                    pixel_samples=10, quiet=True,
                )
                gpu_los.render_engine = GPUEngine(fallback=False, seed=7)
                gpu_los.observe()

                cm = cpu_pipe.samples.mean
                gm = gpu_pipe.samples.mean
                self.assertGreater(cm.sum(), 0.0)
                rel_int = abs(gm.sum() - cm.sum()) / cm.sum()
                corr = float(np.corrcoef(cm, gm)[0, 1])
                self.assertLess(rel_int, 0.01)
                self.assertGreater(corr, 0.999)

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_csg_tessellation_volumes_and_normals(self):
        from math import pi, sqrt, tan
        from raysect.primitive import Box, Cylinder, Intersect, Subtract
        from cherab.core.gpu.csg_tessellate import tessellate_primitive

        w = World()
        half_w = 0.03
        mid = half_w * tan(pi / 3.0) / 2.0
        centre = Box(Point3D(-half_w * 1.001, 0, 0), Point3D(half_w * 1.001, 0.15, 0.06))
        left = Box(Point3D(0, -0.001, -0.001), Point3D(0.06, 0.151, 0.12), transform=translate(half_w, 0, 0) * rotate(30, 0, 0))
        right = Box(Point3D(-0.06, -0.001, -0.001), Point3D(0, 0.151, 0.12), transform=translate(-half_w, 0, 0) * rotate(-30, 0, 0))
        prism = Subtract(Subtract(centre, left), right, parent=w, transform=translate(0, 1e-6, -0.01 - mid))

        stand = Intersect(
            Box(Point3D(-10, -10, -10), Point3D(10, 10, 0)),
            Subtract(Cylinder(0.21, 0.15), Cylinder(0.20, 0.16, transform=translate(0, 0, -0.005)), transform=rotate(0, 90, 0)),
            parent=w,
        )

        for prim, exact_vol, tol in [
            (prism, sqrt(3.0) / 4.0 * 0.06**2 * 0.15, 1e-4),
            (stand, 0.5 * pi * (0.21**2 - 0.20**2) * 0.15, 5e-4),
        ]:
            v, t, _vn, _vnt, _sm = tessellate_primitive(prim)
            v0, v1, v2 = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
            vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
            self.assertGreater(vol, 0.0)
            self.assertLess(abs(vol - exact_vol) / exact_vol, tol)

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_optical_dielectric_emitter_rgb_and_adaptive_sampler_matches_cpu(self):
        from raysect.optical import ConstantSF, d65_white
        from raysect.optical.library import schott
        from raysect.optical.material.emitter import UniformSurfaceEmitter
        from raysect.optical.observer import RGBAdaptiveSampler2D, RGBPipeline2D
        from raysect.primitive import Box, Subtract

        world = World()
        # Large diffuse floor (tests float32 barycentric hit_pt anti-self-intersection!)
        Box(Point3D(-1000, -0.1, -1000), Point3D(1000, 0.0, 1000), parent=world, material=Lambert(ConstantSF(0.6)))
        # Dispersive SF11 glass slab + overhead D65 sphere emitter
        slab = Box(Point3D(-0.12, 0.001, -0.05), Point3D(0.12, 0.16, 0.05), parent=world, material=schott("SF11"))
        slab.material.importance = 2.0
        Sphere(0.3, parent=world, transform=translate(-0.5, 1.5, 0.5), material=UniformSurfaceEmitter(d65_white, scale=4.0))
        # CSG box with rectangular aperture behind slab
        outer = Box(Point3D(-0.2, 0.0, -0.35), Point3D(0.2, 0.2, -0.25))
        hole = Box(Point3D(-0.05, 0.04, -0.36), Point3D(0.05, 0.14, -0.24))
        Subtract(outer, hole, parent=world, material=Lambert(ConstantSF(0.3)))

        cam_tf = translate(0, 0.12, 0.0) * rotate(180, -25, 0) * translate(0, 0, -0.8)

        rgb_cpu = RGBPipeline2D(display_progress=False)
        cam_cpu = PinholeCamera((32, 24), fov=45, parent=world, transform=cam_tf, pipelines=[rgb_cpu])
        cam_cpu.quiet = True
        cam_cpu.ray_importance_sampling = True
        cam_cpu.ray_important_path_weight = 0.5
        cam_cpu.spectral_bins = 8
        cam_cpu.spectral_rays = 8
        cam_cpu.pixel_samples = 64
        cam_cpu.observe()

        rgb_gpu = RGBPipeline2D(display_progress=False)
        sampler = RGBAdaptiveSampler2D(rgb_gpu, min_samples=32)
        cam_gpu = PinholeCamera((32, 24), fov=45, parent=world, transform=cam_tf, pipelines=[rgb_gpu], frame_sampler=sampler)
        cam_gpu.quiet = True
        cam_gpu.ray_importance_sampling = True
        cam_gpu.ray_important_path_weight = 0.5
        cam_gpu.spectral_bins = 8
        cam_gpu.spectral_rays = 8
        cam_gpu.pixel_samples = 64
        cam_gpu.render_engine = GPUEngine(fallback=False, seed=42)
        cam_gpu.observe()
        # Second pass exercises RGBAdaptiveSampler2D sparse pixel subset on GPU
        cam_gpu.observe()

        c_xyz = rgb_cpu.xyz_frame.mean
        g_xyz = rgb_gpu.xyz_frame.mean
        c_err = rgb_cpu.xyz_frame.errors()
        g_err = rgb_gpu.xyz_frame.errors()
        for ch in range(3):
            self.assertGreater(c_xyz[:, :, ch].sum(), 0.0)
            rel = abs(g_xyz[:, :, ch].sum() - c_xyz[:, :, ch].sum()) / c_xyz[:, :, ch].sum()
            corr = float(np.corrcoef(c_xyz[:, :, ch].ravel(), g_xyz[:, :, ch].ravel())[0, 1])
            se = np.hypot(c_err[:, :, ch], g_err[:, :, ch])
            within_3sigma = float((np.abs(g_xyz[:, :, ch] - c_xyz[:, :, ch]) <= 3.0 * np.maximum(se, 1e-12)).mean())
            self.assertLess(rel, 0.04)
            self.assertGreater(within_3sigma, 0.98)
            self.assertGreater(corr, 0.80)

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_optical_hero_wavelength_and_mono_equivalence(self):
        from raysect.optical import ConstantSF, d65_white
        from raysect.optical.library import schott
        from raysect.optical.material.emitter import UniformSurfaceEmitter
        from raysect.optical.observer import RGBPipeline2D
        from raysect.primitive import Box

        world = World()
        Box(Point3D(-100, -0.1, -100), Point3D(100, 0.0, 100), parent=world, material=Lambert(ConstantSF(0.5)))
        Box(Point3D(-0.10, 0.001, -0.05), Point3D(0.10, 0.14, 0.05), parent=world, material=schott("SF11"))
        Sphere(0.35, parent=world, transform=translate(-0.4, 1.4, 0.4), material=UniformSurfaceEmitter(d65_white, scale=4.0))
        cam_tf = translate(0, 0.12, 0.0) * rotate(180, -25, 0) * translate(0, 0, -0.75)

        def run_mode(hero, s_rays, spp, seed):
            rgb = RGBPipeline2D(display_progress=False)
            cam = PinholeCamera((32, 24), fov=45, parent=world, transform=cam_tf, pipelines=[rgb])
            cam.quiet = True
            cam.spectral_bins = 16
            cam.spectral_rays = s_rays
            cam.pixel_samples = spp
            cam.render_engine = GPUEngine(fallback=False, seed=seed, hero_wavelength=hero)
            cam.observe()
            return rgb.xyz_frame.mean.copy(), rgb.xyz_frame.errors().copy()

        m_mono, e_mono = run_mode(hero=False, s_rays=16, spp=64, seed=11)
        m_h16,  e_h16  = run_mode(hero=True,  s_rays=16, spp=64, seed=22)
        m_h1,   e_h1   = run_mode(hero=True,  s_rays=1,  spp=256, seed=33)

        for label, m_test, e_test in [("hero4(16)", m_h16, e_h16), ("hero4(1)", m_h1, e_h1)]:
            for ch in range(3):
                s_ref = float(m_mono[:, :, ch].sum())
                s_tst = float(m_test[:, :, ch].sum())
                se_sum = float(np.sqrt(np.sum(e_mono[:, :, ch] ** 2) + np.sum(e_test[:, :, ch] ** 2)))
                z_sum = abs(s_tst - s_ref) / max(se_sum, 1e-30)
                rel = abs(s_tst - s_ref) / max(s_ref, 1e-30)
                se = np.hypot(e_mono[:, :, ch], e_test[:, :, ch])
                w3 = float((np.abs(m_test[:, :, ch] - m_mono[:, :, ch]) <= 3.0 * np.maximum(se, 1e-12)).mean())
                self.assertLess(z_sum, 3.0, msg=f"{label} ch={ch} z_sum={z_sum:.2f}")
                self.assertLess(rel, 0.05, msg=f"{label} ch={ch} rel={rel:.4f}")
                self.assertGreater(w3, 0.97, msg=f"{label} ch={ch} within_3sigma={w3:.4f}")

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_spectral_line_merging_culling_and_multibatch_gpu_reduction(self):
        from cherab.core.gpu._scene_extract import bake_spectral_plasma_data

        world = World()
        _make_box_mesh(half_extent=3.0, material=AbsorbingSurface(), parent=world)
        plasma, *_ = _build_axisymmetric_test_plasma(world)
        d_alpha = Line(deuterium, 0, (3, 2))
        d_beta = Line(deuterium, 0, (4, 2))
        # Two identical-species D-alpha models (should merge -> 1 line) + out-of-window D-beta (should cull -> 0)
        plasma.models = [
            ExcitationLine(d_alpha),
            ExcitationLine(d_alpha),
            ExcitationLine(d_beta),
        ]

        pm = [p.material for p in world.primitives if type(p.material).__name__ == "PlasmaMaterial"][0]
        baked = bake_spectral_plasma_data(pm, 655.0, 657.2)
        self.assertEqual(baked["n_lines"], 1)
        self.assertEqual(baked["has_bfield"], 0)

        tf = translate(2.0, 0.0, 0.0) * rotate_basis(Vector3D(-1.0, 0.0, 0.0), Vector3D(0.0, 0.0, 1.0))

        # Reference CPU
        cpu_p = SpectralRadiancePipeline0D(display_progress=False)
        cpu_f = FibreOptic([cpu_p], acceptance_angle=4.0, radius=0.005, parent=world, transform=tf, pixel_samples=256, quiet=True)
        cpu_f.min_wavelength = 655.0
        cpu_f.max_wavelength = 657.2
        cpu_f.spectral_bins = 256
        cpu_f.observe()

        # GPU single-batch vs multi-batch (batch_samples_0d=256 with 768 spp -> 3 GPU Chan-merged batches!)
        gpu_p1 = SpectralRadiancePipeline0D(display_progress=False)
        gpu_f1 = FibreOptic([gpu_p1], acceptance_angle=4.0, radius=0.005, parent=world, transform=tf, pixel_samples=768, quiet=True)
        gpu_f1.min_wavelength = 655.0
        gpu_f1.max_wavelength = 657.2
        gpu_f1.spectral_bins = 256
        gpu_f1.render_engine = GPUEngine(fallback=False, seed=77, batch_samples_0d=4096)
        gpu_f1.observe()

        gpu_p3 = SpectralRadiancePipeline0D(display_progress=False)
        gpu_f3 = FibreOptic([gpu_p3], acceptance_angle=4.0, radius=0.005, parent=world, transform=tf, pixel_samples=768, quiet=True)
        gpu_f3.min_wavelength = 655.0
        gpu_f3.max_wavelength = 657.2
        gpu_f3.spectral_bins = 256
        gpu_f3.render_engine = GPUEngine(fallback=False, seed=77, batch_samples_0d=256)
        gpu_f3.observe()

        # Single-batch and 3-batch GPU reduction with identical seed must agree to float32 precision!
        np.testing.assert_allclose(gpu_p1.samples.mean, gpu_p3.samples.mean, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(gpu_p1.samples.variance, gpu_p3.samples.variance, rtol=1e-3, atol=1e-3)

        # And match CPU (including exact 2x sum from the two merged D-alpha ExcitationLine models!)
        rel = abs(gpu_p1.samples.mean.sum() - cpu_p.samples.mean.sum()) / cpu_p.samples.mean.sum()
        corr = float(np.corrcoef(cpu_p.samples.mean, gpu_p1.samples.mean)[0, 1])
        self.assertLess(rel, 0.02)
        self.assertGreater(corr, 0.999)

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_zeeman_zero_bfield_and_broad_bin_erfc_matches_cpu(self):
        from cherab.core.model.lineshape import ZeemanTriplet

        world = World()
        _make_box_mesh(half_extent=3.0, material=AbsorbingSurface(), parent=world)
        plasma, *_ = _build_axisymmetric_test_plasma(world)
        # Explicitly set B = 0 everywhere (common in field-free/test plasmas & X-point nulls!)
        plasma.b_field = Vector3D(0.0, 0.0, 0.0)
        d_alpha = Line(deuterium, 0, (3, 2))
        tf = translate(2.0, 0.0, 0.0) * rotate_basis(Vector3D(-1.0, 0.0, 0.0), Vector3D(0.0, 0.0, 1.0))

        # Test all 3 Zeeman polarisations ("no" -> 1.0x, "pi"/"sigma" -> 0.5x at B=0)
        # AND use broad bins (dwl ~ 0.04 nm > 0.10 * sigma) to exercise simd_shuffle_down erfc!
        sums_gpu = {}
        for pol in ("no", "pi", "sigma"):
            plasma.models = [ExcitationLine(d_alpha, lineshape=ZeemanTriplet, lineshape_kwargs={"polarisation": pol})]

            cpu_p = SpectralRadiancePipeline0D(display_progress=False)
            cpu_sl = SightLine(pipelines=[cpu_p], parent=world, transform=tf, pixel_samples=1, quiet=True)
            cpu_sl.min_wavelength = 655.0
            cpu_sl.max_wavelength = 657.2
            cpu_sl.spectral_bins = 64
            cpu_sl.observe()

            gpu_p = SpectralRadiancePipeline0D(display_progress=False)
            gpu_sl = SightLine(pipelines=[gpu_p], parent=world, transform=tf, pixel_samples=1, quiet=True)
            gpu_sl.min_wavelength = 655.0
            gpu_sl.max_wavelength = 657.2
            gpu_sl.spectral_bins = 64
            gpu_sl.render_engine = GPUEngine(fallback=False, seed=19)
            gpu_sl.observe()

            cs = float(cpu_p.samples.mean.sum())
            gs = float(gpu_p.samples.mean.sum())
            sums_gpu[pol] = gs
            rel = abs(gs - cs) / max(cs, 1e-30)
            corr = float(np.corrcoef(cpu_p.samples.mean, gpu_p.samples.mean)[0, 1])
            self.assertLess(rel, 0.01, msg=f"B=0 Zeeman pol={pol} rel={rel:.4f}")
            self.assertGreater(corr, 0.9995, msg=f"B=0 Zeeman pol={pol} corr={corr:.6f}")

        # Verify exact 0.5x factor for pi & sigma vs unpolarised at B=0
        self.assertAlmostEqual(sums_gpu["pi"] / sums_gpu["no"], 0.5, places=3)
        self.assertAlmostEqual(sums_gpu["sigma"] / sums_gpu["no"], 0.5, places=3)

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_observe_chords_batched_fan_matches_cpu(self):
        world = World()
        _make_box_mesh(half_extent=3.0, material=AbsorbingSurface(), parent=world)
        plasma, *_ = _build_axisymmetric_test_plasma(world)
        d_alpha = Line(deuterium, 0, (3, 2))
        plasma.models = [ExcitationLine(d_alpha), Bremsstrahlung()]

        # 1. Mixed 6-chord spectral fan (4 FibreOptic + 2 SightLine)
        z_aims = [-0.25, -0.10, 0.05, 0.20, -0.15, 0.15]
        cpu_chords, gpu_chords = [], []
        cpu_pipes, gpu_pipes = [], []
        for i, za in enumerate(z_aims):
            tf = translate(2.0, 0.0, 0.0) * rotate_basis(Vector3D(-1.5, 0.1 * (i - 2), za), Vector3D(0.0, 0.0, 1.0))
            cp = SpectralRadiancePipeline0D(display_progress=False)
            gp = SpectralRadiancePipeline0D(display_progress=False)
            if i < 4:
                co = FibreOptic([cp], acceptance_angle=3.0, radius=0.004, parent=world, transform=tf, pixel_samples=256, quiet=True)
                go = FibreOptic([gp], acceptance_angle=3.0, radius=0.004, parent=world, transform=tf, pixel_samples=512, quiet=True)
            else:
                co = SightLine(pipelines=[cp], parent=world, transform=tf, pixel_samples=256, quiet=True)
                go = SightLine(pipelines=[gp], parent=world, transform=tf, pixel_samples=512, quiet=True)
            for o in (co, go):
                o.min_wavelength = 655.0
                o.max_wavelength = 657.2
                o.spectral_bins = 256
            cpu_chords.append(co); gpu_chords.append(go)
            cpu_pipes.append(cp); gpu_pipes.append(gp)

        for co in cpu_chords:
            co.observe()
        eng = GPUEngine(fallback=False, seed=123)
        eng.observe_chords(gpu_chords)

        for i, (cp, gp) in enumerate(zip(cpu_pipes, gpu_pipes)):
            cs = float(cp.samples.mean.sum())
            gs = float(gp.samples.mean.sum())
            rel = abs(gs - cs) / max(cs, 1e-30)
            # Bins of the same ray are strongly correlated; sum(errors) gives the coherent SE
            se = float(np.hypot(cp.samples.errors().sum(), gp.samples.errors().sum()))
            z = abs(gs - cs) / max(se, 1e-30)
            corr = float(np.corrcoef(cp.samples.mean, gp.samples.mean)[0, 1])
            if se > 1e-3 * cs:
                self.assertLess(z, 3.0, msg=f"Fan chord {i} z={z:.2f}")
            self.assertLess(rel, 0.045, msg=f"Fan chord {i} rel={rel:.4f}")
            self.assertGreater(corr, 0.998, msg=f"Fan chord {i} corr={corr:.5f}")

        # 2. Filtered 4-chord Polychromator-style fan
        filt = TrapezoidalFilter(656.1, 1.0, 0.6)
        f_cpu_pipes, f_gpu_pipes = [], []
        f_gpu_chords = []
        for i in range(4):
            tf = translate(2.0, 0.0, 0.0) * rotate_basis(Vector3D(-1.5, 0.0, -0.2 + 0.12 * i), Vector3D(0.0, 0.0, 1.0))
            cp = RadiancePipeline0D(filter=filt)
            gp = RadiancePipeline0D(filter=filt)
            co = FibreOptic([cp], acceptance_angle=3.0, radius=0.004, parent=world, transform=tf, pixel_samples=256, quiet=True)
            go = FibreOptic([gp], acceptance_angle=3.0, radius=0.004, parent=world, transform=tf, pixel_samples=512, quiet=True)
            for o in (co, go):
                o.min_wavelength = 655.0
                o.max_wavelength = 657.2
                o.spectral_bins = 128
            co.observe()
            f_cpu_pipes.append(cp); f_gpu_pipes.append(gp)
            f_gpu_chords.append(go)

        eng.observe_chords(f_gpu_chords)
        for i, (cp, gp) in enumerate(zip(f_cpu_pipes, f_gpu_pipes)):
            rel = abs(gp.value.mean - cp.value.mean) / max(cp.value.mean, 1e-30)
            se = float(np.hypot(cp.value.error(), gp.value.error()))
            z = abs(gp.value.mean - cp.value.mean) / max(se, 1e-30)
            self.assertLess(z, 3.0, msg=f"Filtered fan chord {i} z={z:.2f}")
            self.assertLess(rel, 0.04, msg=f"Filtered fan chord {i} rel={rel:.4f}")

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_stark_broadened_line_matches_cpu(self):
        from cherab.core.model.lineshape import StarkBroadenedLine

        world = World()
        _make_box_mesh(half_extent=3.0, material=AbsorbingSurface(), parent=world)
        # High-density divertor-like regime where Stark Lorentzian wings are prominent
        plasma, *_ = _build_axisymmetric_test_plasma(world, ne_val=2.0e20, ni_val=1.0e19)
        d_beta = Line(deuterium, 0, (4, 2))  # 486.0 nm
        # Lomanowski (2015) Balmer-beta-scale Stark coefficients (c_ij, a_ij, b_ij)
        stark_coeffs = (1.5e-15, 0.67, 0.04)
        tf = translate(2.0, 0.0, 0.0) * rotate_basis(Vector3D(-1.0, 0.0, 0.0), Vector3D(0.0, 0.0, 1.0))

        for label, b_vec, pol, n_bins in [
            ("B=2.5T fine",  Vector3D(0.0, 2.5, 0.5), "no",    512),
            ("B=0T broad",   Vector3D(0.0, 0.0, 0.0), "pi",    128),
        ]:
            plasma.b_field = b_vec
            plasma.models = [
                ExcitationLine(
                    d_beta,
                    lineshape=StarkBroadenedLine,
                    lineshape_kwargs={"stark_model_coefficients": stark_coeffs, "polarisation": pol},
                )
            ]

            cpu_p = SpectralRadiancePipeline0D(display_progress=False)
            cpu_sl = SightLine(pipelines=[cpu_p], parent=world, transform=tf, pixel_samples=1, quiet=True)
            cpu_sl.min_wavelength = 483.0
            cpu_sl.max_wavelength = 489.0
            cpu_sl.spectral_bins = n_bins
            cpu_sl.observe()

            gpu_p = SpectralRadiancePipeline0D(display_progress=False)
            gpu_sl = SightLine(pipelines=[gpu_p], parent=world, transform=tf, pixel_samples=1, quiet=True)
            gpu_sl.min_wavelength = 483.0
            gpu_sl.max_wavelength = 489.0
            gpu_sl.spectral_bins = n_bins
            gpu_sl.render_engine = GPUEngine(fallback=False, seed=31)
            gpu_sl.observe()

            cs = float(cpu_p.samples.mean.sum())
            gs = float(gpu_p.samples.mean.sum())
            rel = abs(gs - cs) / max(cs, 1e-30)
            corr = float(np.corrcoef(cpu_p.samples.mean, gpu_p.samples.mean)[0, 1])
            self.assertGreater(cs, 0.0)
            self.assertLess(rel, 0.015, msg=f"Stark {label} rel={rel:.4f}")
            self.assertGreater(corr, 0.999, msg=f"Stark {label} corr={corr:.6f}")

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_parametrised_zeeman_triplet_matches_cpu(self):
        from cherab.core.model.lineshape import ParametrisedZeemanTriplet

        world = World()
        _make_box_mesh(half_extent=3.0, material=AbsorbingSurface(), parent=world)
        plasma, *_ = _build_axisymmetric_test_plasma(world)
        d_alpha = Line(deuterium, 0, (3, 2))
        tf = translate(2.0, 0.0, 0.0) * rotate_basis(Vector3D(-1.0, 0.0, 0.0), Vector3D(0.0, 0.0, 1.0))

        for label, b_vec, pol in [
            ("B=3.0T unpol", Vector3D(0.0, 3.0, 0.0), "no"),
            ("B=0T sigma",   Vector3D(0.0, 0.0, 0.0), "sigma"),
        ]:
            plasma.b_field = b_vec
            plasma.models = [
                ExcitationLine(
                    d_alpha,
                    lineshape=ParametrisedZeemanTriplet,
                    lineshape_kwargs={"line_parameters": (0.04, 0.25, 0.3), "polarisation": pol},
                )
            ]

            cpu_p = SpectralRadiancePipeline0D(display_progress=False)
            cpu_sl = SightLine(pipelines=[cpu_p], parent=world, transform=tf, pixel_samples=1, quiet=True)
            cpu_sl.min_wavelength = 655.0
            cpu_sl.max_wavelength = 657.2
            cpu_sl.spectral_bins = 256
            cpu_sl.observe()

            gpu_p = SpectralRadiancePipeline0D(display_progress=False)
            gpu_sl = SightLine(pipelines=[gpu_p], parent=world, transform=tf, pixel_samples=1, quiet=True)
            gpu_sl.min_wavelength = 655.0
            gpu_sl.max_wavelength = 657.2
            gpu_sl.spectral_bins = 256
            gpu_sl.render_engine = GPUEngine(fallback=False, seed=41)
            gpu_sl.observe()

            cs = float(cpu_p.samples.mean.sum())
            gs = float(gpu_p.samples.mean.sum())
            rel = abs(gs - cs) / max(cs, 1e-30)
            corr = float(np.corrcoef(cpu_p.samples.mean, gpu_p.samples.mean)[0, 1])
            self.assertLess(rel, 0.015, msg=f"ParamZeeman {label} rel={rel:.4f}")
            self.assertGreater(corr, 0.999, msg=f"ParamZeeman {label} corr={corr:.6f}")

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_pinhole_2d_imaging_spectroscopy_matches_cpu(self):
        from raysect.optical.observer import SpectralPowerPipeline2D, SpectralRadiancePipeline2D
        from cherab.core.model.lineshape import StarkBroadenedLine

        world = World()
        wall_mat = RoughConductor(ConstantSF(2.8), ConstantSF(3.5), roughness=0.25)
        _make_box_mesh(half_extent=3.0, material=wall_mat, parent=world)
        plasma, *_ = _build_axisymmetric_test_plasma(world, ne_val=1.5e20, ni_val=1.0e19)
        plasma.b_field = Vector3D(0.0, 2.0, 0.5)
        d_beta = Line(deuterium, 0, (4, 2))
        plasma.models = [
            ExcitationLine(
                d_beta,
                lineshape=StarkBroadenedLine,
                lineshape_kwargs={"stark_model_coefficients": (1.5e-15, 0.67, 0.04)},
            ),
            Bremsstrahlung(),
        ]

        tf = translate(2.2, 0.0, 0.0) * rotate_basis(Vector3D(-1.0, 0.0, 0.0), Vector3D(0.0, 0.0, 1.0))

        cpu_rad = SpectralRadiancePipeline2D()
        cpu_pow = SpectralPowerPipeline2D()
        cpu_cam = PinholeCamera((12, 8), fov=55, parent=world, transform=tf, pipelines=[cpu_rad, cpu_pow])
        cpu_cam.min_wavelength = 483.5
        cpu_cam.max_wavelength = 488.5
        cpu_cam.spectral_bins = 96
        cpu_cam.pixel_samples = 16
        cpu_cam.quiet = True
        cpu_cam.observe()

        gpu_rad = SpectralRadiancePipeline2D()
        gpu_pow = SpectralPowerPipeline2D()
        gpu_cam = PinholeCamera((12, 8), fov=55, parent=world, transform=tf, pipelines=[gpu_rad, gpu_pow])
        gpu_cam.min_wavelength = 483.5
        gpu_cam.max_wavelength = 488.5
        gpu_cam.spectral_bins = 96
        gpu_cam.pixel_samples = 32
        gpu_cam.quiet = True
        gpu_cam.render_engine = GPUEngine(fallback=False, seed=55)
        gpu_cam.observe()

        for label, cp, gp in [("SpectralRadiance2D", cpu_rad, gpu_rad), ("SpectralPower2D", cpu_pow, gpu_pow)]:
            cm = cp.frame.mean
            gm = gp.frame.mean
            self.assertEqual(gm.shape, (12, 8, 96))
            rel = abs(gm.sum() - cm.sum()) / max(cm.sum(), 1e-30)
            corr = float(np.corrcoef(cm.ravel(), gm.ravel())[0, 1])
            self.assertLess(rel, 0.03, msg=f"{label} rel={rel:.4f}")
            self.assertGreater(corr, 0.99, msg=f"{label} corr={corr:.5f}")

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_beam_cxrs_multi_energy_and_mutation_matches_cpu(self):
        from scipy.constants import atomic_mass, electron_mass
        from raysect.core.workflow import SerialEngine
        from cherab.core import Beam, Maxwellian, Plasma, Species
        from cherab.core.atomic import elements
        from cherab.core.model import BeamCXLine, ParametrisedZeemanTriplet, SingleRayAttenuator
        from cherab.openadas import OpenADAS
        from cherab.tools.plasmas import GaussianVolume

        adas = OpenADAS(permit_extrapolation=True)
        world = World()
        _make_box_mesh(half_extent=3.0, material=RoughConductor(ConstantSF(2.8), ConstantSF(3.5), roughness=0.25), parent=world)

        plasma = Plasma(parent=world)
        ion_density = 8e19
        sigma = 0.25
        temp = 1000.0 + GaussianVolume(3500.0, sigma)
        vel = Vector3D(140e3, -60e3, 30e3)
        d_sp = Species(elements.deuterium, 1, Maxwellian(GaussianVolume(0.94 * ion_density, sigma), temp, vel, elements.deuterium.atomic_weight * atomic_mass))
        c6_sp = Species(elements.carbon, 6, Maxwellian(GaussianVolume(0.02 * ion_density, sigma), temp, vel, elements.carbon.atomic_weight * atomic_mass))
        plasma.b_field = Vector3D(0.0, 2.5, 1.0)
        plasma.electron_distribution = Maxwellian(GaussianVolume((0.94 + 0.02 * 6) * ion_density, sigma), temp, vel, electron_mass)
        plasma.composition = [d_sp, c6_sp]

        beams = []
        for energy in (60000.0, 30000.0):
            b = Beam(parent=world, transform=translate(1.0, 0.0, 0.0) * rotate(90, 0, 0))
            b.plasma = plasma
            b.atomic_data = adas
            b.energy = energy
            b.power = 2.0e6
            b.element = elements.deuterium
            b.sigma = 0.025
            b.divergence_x = 0.5
            b.divergence_y = 0.5
            b.length = 2.0
            b.attenuator = SingleRayAttenuator(step=0.01, clamp_to_zero=True)
            b.models = [
                BeamCXLine(Line(elements.carbon, 5, (8, 7))),
                BeamCXLine(Line(elements.carbon, 5, (8, 7)), lineshape=ParametrisedZeemanTriplet),
            ]
            b.integrator.step = 0.005
            b.integrator.min_samples = 10
            beams.append(b)

        gpu = GPUEngine(fallback=False, seed=71)

        # 1. Batched multi-chord SightLine CXRS fan + filtered RadiancePipeline0D
        x_coords = [-0.20, 0.0, 0.20]
        cpu_chords, gpu_chords = [], []
        for x in x_coords:
            tf = translate(x, 0.0, -1.5)
            co = SightLine(pipelines=[SpectralRadiancePipeline0D(display_progress=False)], parent=world, transform=tf,
                           min_wavelength=527.0, max_wavelength=531.5, spectral_bins=300, pixel_samples=64, quiet=True)
            go = SightLine(pipelines=[SpectralRadiancePipeline0D(display_progress=False)], parent=world, transform=tf,
                           min_wavelength=527.0, max_wavelength=531.5, spectral_bins=300, pixel_samples=128, quiet=True)
            co.observe()
            cpu_chords.append(co)
            gpu_chords.append(go)

        gpu.observe_chords(gpu_chords)
        for i, (co, go) in enumerate(zip(cpu_chords, gpu_chords)):
            cm = np.asarray(co.pipelines[0].samples.mean)
            gm = np.asarray(go.pipelines[0].samples.mean)
            rel = abs(gm.sum() - cm.sum()) / max(cm.sum(), 1e-30)
            corr = float(np.corrcoef(cm, gm)[0, 1])
            self.assertGreater(cm.sum(), 0.0)
            self.assertLess(rel, 0.025, msg=f"Beam CXRS chord {i} rel={rel:.4f}")
            self.assertGreater(corr, 0.999, msg=f"Beam CXRS chord {i} corr={corr:.6f}")

        # 2. Filtered 0D RadiancePipeline0D auto-upgrade on beam scene
        filt = TrapezoidalFilter(529.1, 2.5, 1.5)
        f_cpu = RadiancePipeline0D(filter=filt)
        f_gpu = RadiancePipeline0D(filter=filt)
        tf0 = translate(0.0, 0.0, -1.5)
        oc = SightLine(pipelines=[f_cpu], parent=world, transform=tf0, min_wavelength=527.0, max_wavelength=531.5, spectral_bins=200, pixel_samples=64, quiet=True)
        og = SightLine(pipelines=[f_gpu], parent=world, transform=tf0, min_wavelength=527.0, max_wavelength=531.5, spectral_bins=200, pixel_samples=128, quiet=True)
        og.render_engine = gpu
        oc.observe()
        og.observe()
        self.assertLess(abs(f_gpu.value.mean - f_cpu.value.mean) / max(f_cpu.value.mean, 1e-30), 0.025)

        # 3. Cache invalidation when mutating beam.power (2x power -> 2x radiance)
        base_sum = float(gpu_chords[1].pipelines[0].samples.mean.sum())
        for b in beams:
            b.power *= 2.0
        g_mut = SightLine(pipelines=[SpectralRadiancePipeline0D(display_progress=False)], parent=world, transform=tf0,
                          min_wavelength=527.0, max_wavelength=531.5, spectral_bins=300, pixel_samples=128, quiet=True)
        g_mut.render_engine = gpu
        g_mut.observe()
        mut_sum = float(g_mut.pipelines[0].samples.mean.sum())
        self.assertAlmostEqual(mut_sum / base_sum, 2.0, delta=0.05)

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_beam_emission_mse_and_zero_bfield_matches_cpu(self):
        from scipy.constants import atomic_mass, electron_mass
        from raysect.core.workflow import SerialEngine
        from cherab.core import Beam, Maxwellian, Plasma, Species
        from cherab.core.atomic import elements
        from cherab.core.model import BeamEmissionLine, SingleRayAttenuator
        from cherab.openadas import OpenADAS
        from cherab.tools.plasmas import GaussianVolume

        adas = OpenADAS(permit_extrapolation=True)
        tf_angled = translate(0.6, 0.0, -1.5) * rotate(25, 0, 0)

        for label, b_vec in [("BES/MSE B=3T", Vector3D(0.0, 0.0, 3.0)), ("BES B=0T", Vector3D(0.0, 0.0, 0.0))]:
            world = World()
            plasma = Plasma(parent=world)
            ion_density = 8e19
            sigma = 0.25
            temp = 1000.0 + GaussianVolume(3000.0, sigma)
            vel = Vector3D(0.0, 0.0, 0.0)
            d_sp = Species(elements.deuterium, 1, Maxwellian(GaussianVolume(ion_density, sigma), temp, vel, elements.deuterium.atomic_weight * atomic_mass))
            plasma.b_field = b_vec
            plasma.electron_distribution = Maxwellian(GaussianVolume(ion_density, sigma), temp, vel, electron_mass)
            plasma.composition = [d_sp]

            for energy in (60000.0, 30000.0):
                b = Beam(parent=world, transform=translate(1.0, 0.0, 0.0) * rotate(90, 0, 0))
                b.plasma = plasma
                b.atomic_data = adas
                b.energy = energy
                b.power = 3.0e6
                b.element = elements.deuterium
                b.sigma = 0.025
                b.divergence_x = 0.5
                b.divergence_y = 0.5
                b.length = 2.0
                b.temperature = 50.0
                b.attenuator = SingleRayAttenuator(step=0.01, clamp_to_zero=True)
                b.models = [BeamEmissionLine(Line(elements.deuterium, 0, (3, 2)))]
                b.integrator.step = 0.005
                b.integrator.min_samples = 10

            sl_c = SightLine(pipelines=[SpectralRadiancePipeline0D(display_progress=False)], parent=world, transform=tf_angled,
                             min_wavelength=652.0, max_wavelength=663.0, spectral_bins=800, pixel_samples=1, quiet=True)
            sl_c.render_engine = SerialEngine()
            sl_c.observe()

            sl_g = SightLine(pipelines=[SpectralRadiancePipeline0D(display_progress=False)], parent=world, transform=tf_angled,
                             min_wavelength=652.0, max_wavelength=663.0, spectral_bins=800, pixel_samples=1, quiet=True)
            sl_g.render_engine = GPUEngine(fallback=False, seed=81)
            sl_g.observe()

            cm = np.asarray(sl_c.pipelines[0].samples.mean)
            gm = np.asarray(sl_g.pipelines[0].samples.mean)
            rel = abs(gm.sum() - cm.sum()) / max(cm.sum(), 1e-30)
            corr = float(np.corrcoef(cm, gm)[0, 1])
            self.assertGreater(cm.sum(), 0.0)
            self.assertLess(rel, 0.01, msg=f"{label} rel={rel:.4f}")
            self.assertGreater(corr, 0.9995, msg=f"{label} corr={corr:.6f}")

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_combined_axisymmetric_plasma_and_beam_with_walls_matches_cpu(self):
        from raysect.optical.observer import RadiancePipeline2D, SpectralRadiancePipeline2D
        from cherab.core import Beam
        from cherab.core.model import BeamEmissionLine, SingleRayAttenuator
        from cherab.openadas import OpenADAS

        adas = OpenADAS(permit_extrapolation=True, missing_rates_return_null=True)
        world = World()
        _make_box_mesh(half_extent=3.0, material=RoughConductor(ConstantSF(2.8), ConstantSF(3.5), roughness=0.25), parent=world)
        plasma, *_ = _build_axisymmetric_test_plasma(world, ne_val=5.0e19, ni_val=2.0e17)
        plasma.b_field = Vector3D(0.0, 2.0, 0.5)
        d_alpha = Line(deuterium, 0, (3, 2))
        plasma.models = [ExcitationLine(d_alpha), Bremsstrahlung()]

        # Inject 3D deuterium NBI horizontally through the axisymmetric plasma at Z=0
        b = Beam(parent=world, transform=translate(2.2, 0.0, 0.0) * rotate(90, 0, 0))
        b.plasma = plasma
        b.atomic_data = adas
        b.energy = 60000.0
        b.power = 3.0e6
        b.element = deuterium
        b.sigma = 0.05
        b.divergence_x = 0.5
        b.divergence_y = 0.5
        b.length = 2.5
        b.temperature = 50.0
        b.attenuator = SingleRayAttenuator(step=0.01, clamp_to_zero=True)
        b.models = [BeamEmissionLine(d_alpha)]
        b.integrator.step = 0.01
        b.integrator.min_samples = 10

        # 1. Angled SightLine capturing BOTH thermal plasma D-alpha + Bremsstrahlung AND Doppler/MSE-shifted BES!
        tf_sl = translate(2.0, -1.2, 0.0) * rotate_basis(Vector3D(-0.8, 1.2, 0.0), Vector3D(0.0, 0.0, 1.0))
        sl_c = SightLine(pipelines=[SpectralRadiancePipeline0D(display_progress=False)], parent=world, transform=tf_sl,
                         min_wavelength=653.0, max_wavelength=661.0, spectral_bins=400, pixel_samples=64, quiet=True)
        sl_g = SightLine(pipelines=[SpectralRadiancePipeline0D(display_progress=False)], parent=world, transform=tf_sl,
                         min_wavelength=653.0, max_wavelength=661.0, spectral_bins=400, pixel_samples=128, quiet=True)
        gpu = GPUEngine(fallback=False, seed=91)
        sl_g.render_engine = gpu
        sl_c.observe()
        sl_g.observe()

        cm = np.asarray(sl_c.pipelines[0].samples.mean)
        gm = np.asarray(sl_g.pipelines[0].samples.mean)
        rel = abs(gm.sum() - cm.sum()) / max(cm.sum(), 1e-30)
        corr = float(np.corrcoef(cm, gm)[0, 1])
        self.assertGreater(cm.sum(), 0.0)
        self.assertLess(rel, 0.03, msg=f"Combined plasma+beam SightLine rel={rel:.4f}")
        self.assertGreater(corr, 0.995, msg=f"Combined plasma+beam SightLine corr={corr:.6f}")

        # 2. 2D PinholeCamera SpectralRadiancePipeline2D + RadiancePipeline2D on combined plasma+beam+wall!
        tf_cam = translate(1.2, -1.6, 0.0) * rotate_basis(Vector3D(0.0, 1.0, 0.0), Vector3D(0.0, 0.0, 1.0))
        c_spec = SpectralRadiancePipeline2D()
        c_rad = RadiancePipeline2D(display_progress=False)
        cam_c = PinholeCamera((10, 8), fov=55, parent=world, transform=tf_cam, pipelines=[c_spec, c_rad])
        cam_c.min_wavelength = 653.0
        cam_c.max_wavelength = 661.0
        cam_c.spectral_bins = 128
        cam_c.pixel_samples = 64
        cam_c.quiet = True
        cam_c.observe()

        g_spec = SpectralRadiancePipeline2D()
        cam_g = PinholeCamera((10, 8), fov=55, parent=world, transform=tf_cam, pipelines=[g_spec])
        cam_g.min_wavelength = 653.0
        cam_g.max_wavelength = 661.0
        cam_g.spectral_bins = 128
        cam_g.pixel_samples = 32
        cam_g.quiet = True
        cam_g.render_engine = gpu
        cam_g.observe()

        g_rad = RadiancePipeline2D(display_progress=False)
        cam_gr = PinholeCamera((10, 8), fov=55, parent=world, transform=tf_cam, pipelines=[g_rad])
        cam_gr.min_wavelength = 653.0
        cam_gr.max_wavelength = 661.0
        cam_gr.spectral_bins = 128
        cam_gr.pixel_samples = 32
        cam_gr.quiet = True
        cam_gr.render_engine = gpu
        cam_gr.observe()

        rel_s = abs(g_spec.frame.mean.sum() - c_spec.frame.mean.sum()) / max(c_spec.frame.mean.sum(), 1e-30)
        corr_s = float(np.corrcoef(c_spec.frame.mean.ravel(), g_spec.frame.mean.ravel())[0, 1])
        rel_r = abs(g_rad.frame.mean.sum() - c_rad.frame.mean.sum()) / max(c_rad.frame.mean.sum(), 1e-30)
        self.assertLess(rel_s, 0.035, msg=f"Combined 2D spectral rel={rel_s:.4f}")
        self.assertGreater(corr_s, 0.99, msg=f"Combined 2D spectral corr={corr_s:.5f}")
        self.assertLess(rel_r, 0.035, msg=f"Combined 2D radiance rel={rel_r:.4f}")

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_observer_group_auto_batches_on_metal_engine(self):
        from cherab.tools.observers import FibreOpticGroup

        world = World()
        _make_box_mesh(half_extent=3.0, material=AbsorbingSurface(), parent=world)
        plasma, *_ = _build_axisymmetric_test_plasma(world)
        d_alpha = Line(deuterium, 0, (3, 2))
        plasma.models = [ExcitationLine(d_alpha)]

        def _make_group():
            g = FibreOpticGroup(parent=world, name="TestGroup")
            g.transform = translate(2.0, 0.0, 0.0)
            for i, za in enumerate((-0.15, 0.0, 0.15)):
                f = FibreOptic(transform=rotate_basis(Vector3D(-1.5, 0.0, za), Vector3D(0.0, 0.0, 1.0)), name=str(i))
                g.add_observer(f)
            g.connect_pipelines([SpectralRadiancePipeline0D], [{"name": "Spec"}], suppress_display_progress=True)
            g.acceptance_angle = 2.0
            g.radius = 0.002
            g.min_wavelength = 655.0
            g.max_wavelength = 657.2
            g.spectral_bins = 128
            g.pixel_samples = 64
            g.quiet = True
            return g

        g_cpu = _make_group()
        g_cpu.observe()

        g_gpu = _make_group()
        g_gpu.pixel_samples = 128
        g_gpu.render_engine = GPUEngine(fallback=False, seed=101)
        g_gpu.observe()

        for i, (oc, og) in enumerate(zip(g_cpu.observers, g_gpu.observers)):
            cm = np.asarray(oc.pipelines[0].samples.mean)
            gm = np.asarray(og.pipelines[0].samples.mean)
            rel = abs(gm.sum() - cm.sum()) / max(cm.sum(), 1e-30)
            corr = float(np.corrcoef(cm, gm)[0, 1])
            self.assertGreater(cm.sum(), 0.0)
            self.assertLess(rel, 0.03, msg=f"FibreOpticGroup chord {i} rel={rel:.4f}")
            self.assertGreater(corr, 0.998, msg=f"FibreOpticGroup chord {i} corr={corr:.6f}")

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_axisymmetric_radiation_function_and_volume_transform_matches_cpu(self):
        from raysect.optical.material import VolumeTransform
        from raysect.primitive import Subtract
        from cherab.tools.emitters import RadiationFunction

        world = World()
        _make_box_mesh(half_extent=3.0, material=AbsorbingSurface(), parent=world)

        verts = np.array([[0.8, -0.4], [1.4, -0.4], [1.4, 0.4], [0.8, 0.4]], dtype=np.float64)
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        kd = MeshKDTree2D(verts, tris)
        rad_2d = _PiecewiseMesh2D(kd, verts, tris, [1.0e5, 2.5e5])
        rad_3d = AxisymmetricMapper(rad_2d)

        # Exact make_solps_emitter pattern: Subtract(Cylinder, Cylinder) + VolumeTransform
        lower_z = -0.4
        height = 0.8
        emitter = RadiationFunction(rad_3d, step=0.005)
        mat = VolumeTransform(emitter, transform=translate(0.0, 0.0, -lower_z))
        Subtract(
            Cylinder(1.4, height),
            Cylinder(0.8, height),
            material=mat,
            parent=world,
            transform=translate(0.0, 0.0, lower_z),
        )

        tf = translate(2.2, 0.0, 0.0) * rotate_basis(Vector3D(-1.0, 0.0, 0.0), Vector3D(0.0, 0.0, 1.0))
        p_cpu = PowerPipeline2D(display_progress=False)
        c_cpu = PinholeCamera((16, 12), fov=55, parent=world, transform=tf, pipelines=[p_cpu])
        c_cpu.spectral_bins = 1
        c_cpu.pixel_samples = 8
        c_cpu.quiet = True
        c_cpu.observe()

        p_gpu = PowerPipeline2D(display_progress=False)
        c_gpu = PinholeCamera((16, 12), fov=55, parent=world, transform=tf, pipelines=[p_gpu])
        c_gpu.spectral_bins = 1
        c_gpu.pixel_samples = 16
        c_gpu.quiet = True
        c_gpu.render_engine = GPUEngine(fallback=False, seed=111)
        c_gpu.observe()

        rel = abs(p_gpu.frame.mean.sum() - p_cpu.frame.mean.sum()) / max(p_cpu.frame.mean.sum(), 1e-30)
        corr = float(np.corrcoef(p_cpu.frame.mean.ravel(), p_gpu.frame.mean.ravel())[0, 1])
        self.assertGreater(p_cpu.frame.mean.sum(), 0.0)
        self.assertLess(rel, 0.025, msg=f"VolumeTransform RadiationFunction rel={rel:.4f}")
        self.assertGreater(corr, 0.995, msg=f"VolumeTransform RadiationFunction corr={corr:.5f}")

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_pinhole_rgb_pipeline_on_beam_matches_cpu(self):
        from scipy.constants import atomic_mass, electron_mass
        from raysect.optical.observer import RGBPipeline2D
        from cherab.core import Beam, Maxwellian, Plasma, Species
        from cherab.core.atomic import elements
        from cherab.core.model import BeamCXLine, SingleRayAttenuator
        from cherab.openadas import OpenADAS
        from cherab.tools.plasmas import GaussianVolume

        adas = OpenADAS(permit_extrapolation=True)
        world = World()
        plasma = Plasma(parent=world)
        ion_density = 8e19
        sigma = 0.25
        temp = 1000.0 + GaussianVolume(3000.0, sigma)
        vel = Vector3D(0.0, 0.0, 0.0)
        d_sp = Species(elements.deuterium, 1, Maxwellian(GaussianVolume(0.94 * ion_density, sigma), temp, vel, elements.deuterium.atomic_weight * atomic_mass))
        c6_sp = Species(elements.carbon, 6, Maxwellian(GaussianVolume(0.02 * ion_density, sigma), temp, vel, elements.carbon.atomic_weight * atomic_mass))
        plasma.b_field = Vector3D(0.0, 0.0, 0.0)
        plasma.electron_distribution = Maxwellian(GaussianVolume((0.94 + 0.02 * 6) * ion_density, sigma), temp, vel, electron_mass)
        plasma.composition = [d_sp, c6_sp]

        b = Beam(parent=world, transform=translate(1.0, 0.0, 0.0) * rotate(90, 0, 0))
        b.plasma = plasma
        b.atomic_data = adas
        b.energy = 60000.0
        b.power = 3.0e6
        b.element = elements.deuterium
        b.sigma = 0.04
        b.divergence_x = 0.5
        b.divergence_y = 0.5
        b.length = 2.0
        b.attenuator = SingleRayAttenuator(step=0.01, clamp_to_zero=True)
        b.models = [BeamCXLine(Line(elements.carbon, 5, (8, 7)))]
        b.integrator.step = 0.005
        b.integrator.min_samples = 10

        tf = translate(0.0, 0.0, -1.5)
        rgb_cpu = RGBPipeline2D(display_progress=False)
        cam_c = PinholeCamera((16, 12), fov=55, parent=world, transform=tf, pipelines=[rgb_cpu])
        cam_c.spectral_rays = 1
        cam_c.spectral_bins = 21
        cam_c.pixel_samples = 256
        cam_c.quiet = True
        cam_c.observe()

        rgb_gpu = RGBPipeline2D(display_progress=False)
        cam_g = PinholeCamera((16, 12), fov=55, parent=world, transform=tf, pipelines=[rgb_gpu])
        cam_g.spectral_rays = 1
        cam_g.spectral_bins = 21
        cam_g.pixel_samples = 128
        cam_g.quiet = True
        cam_g.render_engine = GPUEngine(fallback=False, seed=121)
        cam_g.observe()

        cm = np.asarray(rgb_cpu.xyz_frame.mean)
        gm = np.asarray(rgb_gpu.xyz_frame.mean)
        self.assertGreater(cm.sum(), 0.0)
        rel = abs(gm.sum() - cm.sum()) / max(cm.sum(), 1e-30)
        corr = float(np.corrcoef(cm.ravel(), gm.ravel())[0, 1])
        self.assertLess(rel, 0.03, msg=f"Beam RGBPipeline2D rel={rel:.4f}")
        self.assertGreater(corr, 0.99, msg=f"Beam RGBPipeline2D corr={corr:.5f}")

    def test_unsupported_scene_fallback_and_strict_mode(self):
        from raysect.primitive import Cone

        world = World()
        Cone(0.5, 1.0, parent=world, material=AbsorbingSurface())
        tf = translate(0, 0, -2.0)

        # Strict mode raises UnsupportedGPUSceneError (when a GPU backend is available)
        if is_gpu_available():
            pipe = PowerPipeline2D(display_progress=False)
            cam = PinholeCamera((8, 8), parent=world, pipelines=[pipe], transform=tf)
            cam.pixel_samples = 2
            cam.spectral_bins = 1
            cam.quiet = True
            cam.render_engine = GPUEngine(fallback=False)
            with self.assertRaises(UnsupportedGPUSceneError):
                cam.observe()

        # Fallback mode succeeds cleanly with CPU MulticoreEngine
        pipe = PowerPipeline2D(display_progress=False)
        cam = PinholeCamera((8, 8), parent=world, pipelines=[pipe], transform=tf)
        cam.pixel_samples = 2
        cam.spectral_bins = 1
        cam.quiet = True
        cam.render_engine = GPUEngine(fallback=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cam.observe()
        self.assertIsNotNone(pipe.frame)
        self.assertEqual(pipe.frame.shape, (8, 8))

    @unittest.skipUnless(is_metal_available(), "Apple Metal ray tracing not available")
    def test_metal_engine_direct_compatibility(self):
        world = World()
        _make_box_mesh(half_extent=3.5, material=AbsorbingSurface(), parent=world)
        _build_axisymmetric_test_plasma(world)
        tf = translate(2.5, 0.0, 0.0) * rotate_basis(Vector3D(-1, 0, 0), Vector3D(0, 0, 1))

        pipe = PowerPipeline2D(display_progress=False)
        cam = PinholeCamera((8, 8), parent=world, pipelines=[pipe], transform=tf)
        cam.pixel_samples = 4
        cam.spectral_bins = 1
        cam.quiet = True
        cam.render_engine = MetalEngine(fallback=False, seed=42)
        cam.observe()
        self.assertGreater(float(np.max(pipe.frame.mean)), 0.0)

    def test_cuda_engine_unavailable_fallback_and_mock_contract(self):
        world = World()
        _make_box_mesh(half_extent=3.5, material=AbsorbingSurface(), parent=world)
        _build_axisymmetric_test_plasma(world)
        tf = translate(2.5, 0.0, 0.0) * rotate_basis(Vector3D(-1, 0, 0), Vector3D(0, 0, 1))

        if not is_cuda_available():
            pipe_strict = PowerPipeline2D(display_progress=False)
            cam_s = PinholeCamera((4, 4), parent=world, pipelines=[pipe_strict], transform=tf)
            cam_s.pixel_samples = 2
            cam_s.spectral_bins = 1
            cam_s.quiet = True
            cam_s.render_engine = CUDAEngine(fallback=False)
            with self.assertRaises(RuntimeError):
                cam_s.observe()

        # Verify CUDAEngine contract via a lightweight mock backend (no .metal shader reads!)
        calls = {}

        class _MockCudaBackend:
            @staticmethod
            def is_available():
                return True

            @staticmethod
            def build_scene(shader_src, meshes, inst_tfs, inst_nmats, inst_meta,
                            mat_types, mat_rough, mat_nk_off, nk_tbl, plasma):
                calls["shader_src"] = shader_src
                calls["n_meshes"] = len(meshes)
                calls["has_plasma"] = plasma is not None
                return object()

            @staticmethod
            def render_pinhole_power(handle, cam_dict, chan_scales, batch_spp):
                calls["nx"] = cam_dict["nx"]
                calls["ny"] = cam_dict["ny"]
                nx, ny = cam_dict["nx"], cam_dict["ny"]
                mean = np.full((nx, ny), 42.0, dtype=np.float64)
                var = np.full((nx, ny), 0.25, dtype=np.float64)
                return mean, var, nx * ny * cam_dict["spp"]

        eng = CUDAEngine(fallback=False, seed=7)
        eng._backend = _MockCudaBackend()
        pipe = PowerPipeline2D(display_progress=False)
        cam = PinholeCamera((6, 4), parent=world, pipelines=[pipe], transform=tf)
        cam.pixel_samples = 4
        cam.spectral_bins = 1
        cam.quiet = True
        cam.render_engine = eng
        cam.observe()

        self.assertEqual(calls["shader_src"], "")
        self.assertTrue(calls["has_plasma"])
        self.assertEqual((calls["nx"], calls["ny"]), (6, 4))
        self.assertTrue(np.all(pipe.frame.mean > 0.0))

    @unittest.skipUnless(is_gpu_available() and hasattr(os, "fork"), "Requires GPU backend and os.fork()")
    def test_gpu_handle_cleanup_safe_after_fork(self):
        world = World()
        _make_box_mesh(half_extent=3.5, material=AbsorbingSurface(), parent=world)
        _build_axisymmetric_test_plasma(world)
        tf = translate(2.5, 0.0, 0.0) * rotate_basis(Vector3D(-1, 0, 0), Vector3D(0, 0, 1))

        eng = GPUEngine(fallback=False, seed=321)
        pipe = PowerPipeline2D(display_progress=False)
        cam = PinholeCamera((8, 8), parent=world, pipelines=[pipe], transform=tf)
        cam.pixel_samples = 4
        cam.spectral_bins = 1
        cam.quiet = True
        cam.render_engine = eng
        cam.observe()
        before = pipe.frame.mean.copy()

        pid = os.fork()
        if pid == 0:
            try:
                eng.clear_cache()
                os._exit(0)
            except BaseException:
                os._exit(2)
        _, status = os.waitpid(pid, 0)
        self.assertTrue(os.WIFEXITED(status), msg=f"Child did not exit cleanly (status={status})")
        self.assertEqual(os.WEXITSTATUS(status), 0)

        # Parent GPU handle must remain intact and render cleanly (reset pass counter for deterministic parity)
        eng._pass_counter = 0
        cam.observe()
        np.testing.assert_allclose(pipe.frame.mean, before, rtol=1e-5)

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_moving_geometry_updates_gpu_scene(self):
        from raysect.optical.material import UniformSurfaceEmitter
        from raysect.optical.spectralfunction import ConstantSF
        from raysect.primitive import Sphere

        world = World()
        sphere = Sphere(0.4, parent=world, transform=translate(0.0, 0.0, 2.0), material=UniformSurfaceEmitter(ConstantSF(10.0)))
        eng = GPUEngine(fallback=False, seed=77)

        pipe1 = PowerPipeline2D(display_progress=False)
        cam = PinholeCamera((16, 16), parent=world, pipelines=[pipe1], fov=45)
        cam.pixel_samples = 8
        cam.spectral_bins = 1
        cam.quiet = True
        cam.render_engine = eng
        cam.observe()
        hit_sum = float(np.sum(pipe1.frame.mean))
        self.assertGreater(hit_sum, 0.0)

        # Move sphere 10 m out of frame WITHOUT calling clear_cache()
        sphere.transform = translate(10.0, 0.0, 2.0)
        pipe2 = PowerPipeline2D(display_progress=False)
        cam.pipelines = [pipe2]
        cam.observe()
        moved_sum = float(np.sum(pipe2.frame.mean))
        self.assertEqual(moved_sum, 0.0, msg=f"Stale GPU scene reused after moving sphere (sum={moved_sum})")

        # Move sphere back and change its radius
        sphere.transform = translate(0.0, 0.0, 2.0)
        sphere.radius = 0.8
        pipe3 = PowerPipeline2D(display_progress=False)
        cam.pipelines = [pipe3]
        cam.observe()
        bigger_sum = float(np.sum(pipe3.frame.mean))
        self.assertGreater(bigger_sum, hit_sum * 2.0)

    @unittest.skipUnless(is_gpu_available(), "No GPU ray-tracing backend (Metal or CUDA) available")
    def test_radfunc_inplace_array_mutation_invalidates_gpu_cache(self):
        from cherab.tools.emitters import RadiationFunction
        from raysect.primitive import Cylinder

        verts = np.array([[0.8, -0.5], [1.6, -0.5], [1.6, 0.5], [0.8, 0.5]], dtype=np.float64)
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        kd = MeshKDTree2D(verts, tris)
        tri_vals = np.array([1.0e5, 1.0e5], dtype=np.float64)
        f2d = _PiecewiseMesh2D(kd, verts, tris, tri_vals)
        # Share the underlying array in-place (like SOLPSFunction2D._grid_data)
        backing = f2d._mesh.__getstate__()[0]

        world = World()
        _make_box_mesh(half_extent=3.5, material=AbsorbingSurface(), parent=world)
        Cylinder(
            1.7, 1.2, parent=world, transform=translate(0.0, 0.0, -0.6),
            material=RadiationFunction(AxisymmetricMapper(f2d)),
        )

        eng = GPUEngine(fallback=False, seed=88)
        tf = translate(2.5, 0.0, 0.0) * rotate_basis(Vector3D(-1, 0, 0), Vector3D(0, 0, 1))
        pipe1 = PowerPipeline2D(display_progress=False)
        cam = PinholeCamera((12, 12), parent=world, pipelines=[pipe1], transform=tf)
        cam.pixel_samples = 8
        cam.spectral_bins = 1
        cam.quiet = True
        cam.render_engine = eng
        cam.observe()
        s1 = float(np.sum(pipe1.frame.mean))
        self.assertGreater(s1, 0.0)

        # Mutate backing array in-place WITHOUT clear_cache()
        backing *= 2.0
        eng._pass_counter = 0
        pipe2 = PowerPipeline2D(display_progress=False)
        cam.pipelines = [pipe2]
        cam.observe()
        s2 = float(np.sum(pipe2.frame.mean))
        self.assertAlmostEqual(s2 / s1, 2.0, places=5)


if __name__ == "__main__":
    unittest.main()
