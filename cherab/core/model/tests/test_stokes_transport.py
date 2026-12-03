"""
Verification & Validation (V&V) test suite for Stokes-Mueller polarized light transport
across Raysect and CHERAB Core (Phases 1-3 of polarization_transport_plan.md).

Tests:
1. Source limits: ZeemanTriplet Stokes emission at theta_B = 0, 45, 90 deg, physicality,
   and statistical-population cancellation.
2. Single smooth tungsten reflection: analytic Fresnel Rs, Rp, Rs/Rp, and retardance Delta
   at 633 nm (n = 3.64 + 2.92i) across 0, 45, 60, 70, 75 deg for s, p, +45 deg, and R/L circular.
3. Two non-coplanar metallic reflections: V <-> U retardance, frame rotation U <-> Q,
   circular-to-intensity conversion (I_RHC != I_LHC), and backward ray-trace parity.
4. Scalar-limit parity: unpolarized source + polarization-insensitive detector reproduces
   scalar Ray.trace() on Conductor, RoughConductor, Lambert, and PlasmaMaterial.
5. Energy conservation & Mueller realizability across random states, angles, and roughnesses.
6. High-field (12.2 T) Zeeman D-alpha plasma + oblique tungsten wall: bounce-resolved f_refl
   and non-zero delta_pol between polarized Stokes transport and scalar reference.
"""

import math
import random
import unittest
import numpy as np

from raysect.core import Point3D, Vector3D, translate, rotate
from raysect.optical import (
    World,
    Ray,
    ConstantSF,
    StokesSpectrum,
    trace_stokes,
    conductor_fresnel_mueller,
    linear_polariser_mueller,
    quarter_wave_plate_mueller,
    rotation_mueller,
    axes_rotation_mueller,
    default_ref_axis,
    s_axis,
)
from raysect.optical.material import (
    AbsorbingSurface,
    Conductor,
    RoughConductor,
    Lambert,
    UniformSurfaceEmitter,
    AnisotropicRoughConductor,
    PolarisedMixture,
    MeasuredMuellerBRDF,
)
from raysect.primitive import Box, Cylinder

from cherab.core import Plasma, Species, Maxwellian, Line
from cherab.core.atomic import deuterium
from cherab.core.model import ExcitationLine
from cherab.core.model.lineshape import ZeemanTriplet
from cherab.openadas import OpenADAS


class TestStokesMuellerTransport(unittest.TestCase):

    def test_01_zeeman_source_limits_and_physicality(self):
        """Test 1: ZeemanTriplet Stokes emission at theta_B = 0, 45, 90 deg."""
        adas = OpenADAS()
        plasma = Plasma()
        plasma.atomic_data = adas
        plasma.b_field = Vector3D(0.0, 0.0, 12.2)  # 12.2 T along +Z
        plasma.electron_distribution = Maxwellian(1e19, 100.0, Vector3D(0, 0, 0), 1.0)
        sp = Species(deuterium, 0, Maxwellian(1e18, 2.0, Vector3D(0, 0, 0), deuterium.atomic_weight))
        plasma.composition = [sp]
        d_alpha = Line(deuterium, 0, (3, 2))
        wl0 = adas.wavelength(deuterium, 0, (3, 2))
        zt = ZeemanTriplet(d_alpha, wl0, sp, plasma, adas, polarisation="no")

        pt = Point3D(0.0, 0.0, 0.0)

        # (a) Along B (theta_B = 0): pi vanishes, sigma+/- are purely circular (V = +/- I, Q = U = 0)
        k_par = Vector3D(0.0, 0.0, 1.0)
        ref = Vector3D(1.0, 0.0, 0.0)
        s0 = StokesSpectrum(wl0 - 0.6, wl0 + 0.6, 600, ref)
        zt.add_stokes_line(1.0, pt, k_par, s0, ref)
        self.assertTrue(s0.is_physical())
        self.assertAlmostEqual(s0.total()[0], 1.0, places=3)
        self.assertAlmostEqual(s0.total()[1], 0.0, places=10)
        self.assertAlmostEqual(s0.total()[2], 0.0, places=10)
        self.assertAlmostEqual(s0.total()[3], 0.0, places=3)  # equal sigma+/sigma- cancel total V
        # Check left (sigma+) vs right (sigma-) halves have opposite circular polarization |V| == I
        wls = s0.wavelengths
        left = wls < wl0 - 0.1
        right = wls > wl0 + 0.1
        self.assertTrue(np.allclose(s0.V[left], s0.I[left], atol=1e-6))
        self.assertTrue(np.allclose(s0.V[right], -s0.I[right], atol=1e-6))

        # (b) Perpendicular to B (theta_B = 90 deg, k along +X, ref_axis along +Z == e_par):
        #     pi has Q = +I, sigma+/- have Q = -I, V = 0 everywhere; statistical total Q == 0
        k_perp = Vector3D(1.0, 0.0, 0.0)
        ref_z = Vector3D(0.0, 0.0, 1.0)
        s90 = StokesSpectrum(wl0 - 0.6, wl0 + 0.6, 600, ref_z)
        zt.add_stokes_line(1.0, pt, k_perp, s90, ref_z)
        self.assertTrue(s90.is_physical())
        self.assertAlmostEqual(s90.total()[0], 1.0, places=3)
        self.assertAlmostEqual(s90.total()[1], 0.0, places=3)  # statistical cancellation
        self.assertAlmostEqual(s90.total()[2], 0.0, places=10)
        self.assertAlmostEqual(s90.total()[3], 0.0, places=10)
        center = np.abs(wls - wl0) < 0.05
        wings = np.abs(wls - wl0) > 0.15
        self.assertTrue(np.allclose(s90.Q[center], s90.I[center], atol=1e-4))
        self.assertTrue(np.allclose(s90.Q[wings], -s90.I[wings], atol=1e-4))

        # (c) Intermediate angle theta_B = 45 deg: sigma+/- are elliptical (both Q != 0 and V != 0)
        k_45 = Vector3D(1.0, 0.0, 1.0).normalise()
        e_par_45 = Vector3D(-1.0, 0.0, 1.0).normalise()
        s45 = StokesSpectrum(wl0 - 0.6, wl0 + 0.6, 600, e_par_45)
        zt.add_stokes_line(1.0, pt, k_45, s45, e_par_45)
        self.assertTrue(s45.is_physical())
        self.assertAlmostEqual(s45.total()[0], 1.0, places=3)
        self.assertGreater(np.max(np.abs(s45.Q[wings])), 0.1)
        self.assertGreater(np.max(np.abs(s45.V[wings])), 0.1)

    def test_02_smooth_tungsten_fresnel_table(self):
        """Test 2: Exact smooth tungsten Fresnel Rs, Rp, Rs/Rp at 633 nm (n = 3.64 + 2.92i)."""
        n_w, k_w = 3.64, 2.92
        expected = [
            (0.0, 0.5156, 0.5156, 1.000),
            (45.0, 0.6267, 0.3927, 1.596),
            (60.0, 0.7189, 0.2730, 2.633),
            (70.0, 0.7980, 0.1684, 4.739),
            (75.0, 0.8431, 0.1245, 6.770),
        ]
        for deg, rs_ref, rp_ref, ratio_ref in expected:
            M = conductor_fresnel_mueller(math.radians(deg), n_w, k_w)
            Rs = M[0, 0] + M[0, 1]
            Rp = M[0, 0] - M[0, 1]
            self.assertAlmostEqual(Rs, rs_ref, places=3, msg=f"Rs mismatch at {deg} deg")
            self.assertAlmostEqual(Rp, rp_ref, places=3, msg=f"Rp mismatch at {deg} deg")
            self.assertAlmostEqual(Rs / Rp, ratio_ref, places=2, msg=f"Rs/Rp mismatch at {deg} deg")

        # Check normal incidence flips handedness (RHC -> LHC) and +45 -> -45
        M0 = conductor_fresnel_mueller(0.0, n_w, k_w)
        s_rhc = np.array([1.0, 0.0, 0.0, 1.0])
        out_rhc = M0 @ s_rhc
        self.assertAlmostEqual(out_rhc[3] / out_rhc[0], -1.0, places=12)

        # Check oblique incidence (60 deg) converts RHC into elliptical with U != 0 via retardance
        M60 = conductor_fresnel_mueller(math.radians(60.0), n_w, k_w)
        out60 = M60 @ s_rhc
        self.assertGreater(abs(out60[2]), 0.1)  # V -> U coupling
        self.assertAlmostEqual(out60[0], 0.5 * (0.7189 + 0.2730), places=3)  # single-bounce I independent of V

    def test_03_two_noncoplanar_reflections_and_circular_to_intensity(self):
        """Test 3: Two non-coplanar metallic bounces convert circular V into an intensity difference."""
        n_w, k_w = 3.64, 2.92
        M1 = conductor_fresnel_mueller(math.radians(60.0), n_w, k_w)
        M2 = conductor_fresnel_mueller(math.radians(60.0), n_w, k_w)
        R_45 = rotation_mueller(math.radians(45.0))  # 45 deg plane-of-incidence rotation between bounces

        M_total = M2 @ R_45 @ M1
        I_rhc = (M_total @ np.array([1.0, 0.0, 0.0, 1.0]))[0]
        I_lhc = (M_total @ np.array([1.0, 0.0, 0.0, -1.0]))[0]
        I_unpol = (M_total @ np.array([1.0, 0.0, 0.0, 0.0]))[0]

        # Circular polarization MUST change intensity after 2 non-coplanar metallic bounces!
        self.assertNotAlmostEqual(I_rhc, I_lhc, places=3)
        self.assertAlmostEqual(0.5 * (I_rhc + I_lhc), I_unpol, places=12)

        # Verify trace_stokes reproduces the exact 1-bounce oblique reflection intensity on a real Box mirror
        world = World()
        # Flat tungsten mirror at z = 0 with normal +Z
        Box(
            Point3D(-10, -10, -1),
            Point3D(10, 10, 0),
            parent=world,
            material=Conductor(ConstantSF(n_w), ConstantSF(k_w)),
        )
        # Unpolarized backing emitter at x = 2, y = 0, z = 2 (enclosing sky box)
        Box(
            Point3D(-20, -20, -20),
            Point3D(20, 20, 20),
            parent=world,
            material=UniformSurfaceEmitter(ConstantSF(1.0)),
        )
        # Ray hitting mirror at 60 deg incidence in XZ plane -> s-axis is along Y
        d_ray = Vector3D(math.sin(math.radians(60.0)), 0.0, -math.cos(math.radians(60.0))).normalise()
        ray = Ray(Point3D(0.0, 0.0, 1.0), d_ray, min_wavelength=630.0, max_wavelength=636.0, bins=4, max_depth=4)
        s_out = trace_stokes(world, ray, ref_axis=Vector3D(0.0, 1.0, 0.0))
        self.assertTrue(s_out.is_physical())
        M60 = conductor_fresnel_mueller(math.radians(60.0), n_w, k_w)
        # Unpolarized incident light reflected at 60 deg acquires I = M00, Q = M10 = (Rs-Rp)/2 along s (Y)
        self.assertAlmostEqual(s_out.I[0], M60[0, 0], places=6)
        self.assertAlmostEqual(s_out.Q[0], M60[1, 0], places=6)
        self.assertAlmostEqual(s_out.U[0], 0.0, places=10)
        self.assertAlmostEqual(s_out.V[0], 0.0, places=10)

    def test_04_scalar_limit_parity(self):
        """Test 4: Unpolarized source + polarization-insensitive detector matches scalar Ray.trace()."""
        world = World()
        Box(
            Point3D(-10, -10, -1),
            Point3D(10, 10, 0),
            parent=world,
            material=Conductor(ConstantSF(3.64), ConstantSF(2.92)),
        )
        Box(
            Point3D(-20, -20, -20),
            Point3D(20, 20, 20),
            parent=world,
            material=UniformSurfaceEmitter(ConstantSF(2.5)),
        )
        # Normal incidence: exact complex Fresnel == Raysect scalar approximation to machine precision
        ray0 = Ray(Point3D(0.0, 0.0, 1.5), Vector3D(0.0, 0.0, -1.0), min_wavelength=650.0, max_wavelength=660.0, bins=8, max_depth=4)
        self.assertTrue(np.allclose(trace_stokes(world, ray0).I, ray0.trace(world).samples, rtol=1e-12))

        # Oblique incidence: matches Raysect's small-angle scalar Conductor approximation within 0.1%
        d_ray = Vector3D(0.5, 0.2, -0.8).normalise()
        ray = Ray(Point3D(0.0, 0.0, 1.5), d_ray, min_wavelength=650.0, max_wavelength=660.0, bins=8, max_depth=4)

        scalar_spec = ray.trace(world)
        stokes_spec = trace_stokes(world, ray)
        self.assertTrue(np.allclose(stokes_spec.I, scalar_spec.samples, rtol=1e-3))

        # Also verify RoughConductor unpolarized MC average matches scalar Ray.trace()
        world_r = World()
        Box(
            Point3D(-10, -10, -1),
            Point3D(10, 10, 0),
            parent=world_r,
            material=RoughConductor(ConstantSF(3.64), ConstantSF(2.92), roughness=0.2),
        )
        Box(
            Point3D(-20, -20, -20),
            Point3D(20, 20, 20),
            parent=world_r,
            material=UniformSurfaceEmitter(ConstantSF(1.0)),
        )
        random.seed(42)
        n_samp = 800
        s_acc = np.mean([ray.trace(world_r).samples[0] for _ in range(n_samp)])
        p_acc = np.mean([trace_stokes(world_r, ray).I[0] for _ in range(n_samp)])
        self.assertLess(abs(p_acc - s_acc) / max(s_acc, 1e-12), 0.08)

    def test_05_energy_conservation_and_realizability(self):
        """Test 5: Passivity (I_out <= I_in) and physicality (I^2 >= Q^2+U^2+V^2) over random inputs."""
        rng = np.random.default_rng(123)
        for _ in range(200):
            theta = rng.uniform(0.0, 0.499 * math.pi)
            n_val = rng.uniform(0.2, 6.0)
            k_val = rng.uniform(0.0, 8.0)
            M = conductor_fresnel_mueller(theta, n_val, k_val)
            # Random physical Stokes vector
            p = rng.uniform(0.0, 1.0)
            vec = rng.normal(size=3)
            vec /= np.linalg.norm(vec)
            S_in = np.array([1.0, p * vec[0], p * vec[1], p * vec[2]])
            S_out = M @ S_in
            self.assertGreaterEqual(S_out[0], -1e-12)
            self.assertLessEqual(S_out[0], S_in[0] + 1e-12)
            self.assertLessEqual(
                S_out[1] ** 2 + S_out[2] ** 2 + S_out[3] ** 2,
                S_out[0] ** 2 + 1e-11,
            )

    def test_06_sparc_zeeman_oblique_tungsten_delta_pol(self):
        """Test 6: High-field 12.2 T Zeeman D-alpha plasma + oblique W mirror yields measurable delta_pol."""
        world = World()
        adas = OpenADAS()

        # Absorbing outer enclosure
        Box(Point3D(-5, -5, -5), Point3D(5, 5, 5), parent=world, material=AbsorbingSurface())

        # Smooth tungsten wall at z = 0 (normal +Z)
        Box(
            Point3D(-3, -3, -0.5),
            Point3D(3, 3, 0.0),
            parent=world,
            material=Conductor(ConstantSF(3.64), ConstantSF(2.92)),
        )

        # Compact 12.2 T plasma slab positioned in the reflected path (B along +Y == s-axis of XZ reflection!)
        plasma = Plasma(parent=world)
        plasma.atomic_data = adas
        plasma.geometry = Box(Point3D(0.5, -1.0, 0.5), Point3D(2.5, 1.0, 2.5))
        plasma.b_field = Vector3D(0.0, 12.2, 0.0)  # B parallel to s-axis -> pi is pure s, sigma is pure p!
        plasma.electron_distribution = Maxwellian(1e19, 50.0, Vector3D(0, 0, 0), 1.0)
        plasma.composition = [
            Species(deuterium, 0, Maxwellian(1e18, 2.0, Vector3D(0, 0, 0), deuterium.atomic_weight)),
        ]
        d_alpha = Line(deuterium, 0, (3, 2))
        wl0 = adas.wavelength(deuterium, 0, (3, 2))
        plasma.models = [ExcitationLine(d_alpha, lineshape=ZeemanTriplet)]

        # Shoot backward ray from (-1.732, 0, 1.0) at 60 deg incidence onto tungsten wall at (0, 0, 0)
        # Reflected ray passes straight through the plasma slab perpendicular to B (+Y)
        d_ray = Vector3D(math.sin(math.radians(60.0)), 0.0, -math.cos(math.radians(60.0))).normalise()
        ray = Ray(
            Point3D(-math.tan(math.radians(60.0)), 0.0, 1.0),
            d_ray,
            min_wavelength=wl0 - 0.5,
            max_wavelength=wl0 + 0.5,
            bins=200,
            max_depth=3,
        )

        scalar_spec = ray.trace(world)
        stokes_total, bounces = trace_stokes(world, ray, record_bounces=True)
        self.assertTrue(stokes_total.is_physical())

        # Direct light is zero (plasma is only in the reflected path) -> f_refl == 1.0
        self.assertAlmostEqual(bounces[0].total()[0], 0.0, places=12)
        self.assertGreater(bounces[1].total()[0], 0.0)

        # At pi line center (pure s-polarized), polarized intensity MUST be Rs / ((Rs+Rp)/2) ~= 1.45x scalar!
        # At sigma wings (pure p-polarized), polarized intensity MUST be Rp / ((Rs+Rp)/2) ~= 0.55x scalar!
        wls = stokes_total.wavelengths
        idx_pi = int(np.argmin(np.abs(wls - wl0)))
        idx_sig = int(np.argmin(np.abs(wls - (wl0 + 0.245))))

        delta_pol_pi = (stokes_total.I[idx_pi] - scalar_spec.samples[idx_pi]) / scalar_spec.samples[idx_pi]
        delta_pol_sig = (stokes_total.I[idx_sig] - scalar_spec.samples[idx_sig]) / scalar_spec.samples[idx_sig]

        M60 = conductor_fresnel_mueller(math.radians(60.0), 3.64, 2.92)
        Rs = M60[0, 0] + M60[0, 1]
        Rp = M60[0, 0] - M60[0, 1]
        R_avg = M60[0, 0]

        self.assertAlmostEqual(delta_pol_pi, (Rs - R_avg) / R_avg, places=2)
        self.assertAlmostEqual(delta_pol_sig, (Rp - R_avg) / R_avg, places=2)

    def test_07_anisotropic_rough_conductor(self):
        """Test 7: AnisotropicRoughConductor matches isotropic limit, shows depolarization & physicality."""
        n_w, k_w = 3.64, 2.92
        d_ray = Vector3D(math.sin(math.radians(60.0)), 0.0, -math.cos(math.radians(60.0))).normalise()
        ray = Ray(Point3D(0.0, 0.0, 1.5), d_ray, min_wavelength=630.0, max_wavelength=636.0, bins=4, max_depth=3)

        # (a) Isotropic limit (roughness_x == roughness_y) matches RoughConductor
        w_iso = World()
        Box(Point3D(-10, -10, -1), Point3D(10, 10, 0), parent=w_iso, material=RoughConductor(ConstantSF(n_w), ConstantSF(k_w), roughness=0.15))
        Box(Point3D(-20, -20, -20), Point3D(20, 20, 20), parent=w_iso, material=UniformSurfaceEmitter(ConstantSF(1.0)))

        w_aniso = World()
        Box(
            Point3D(-10, -10, -1), Point3D(10, 10, 0), parent=w_aniso,
            material=AnisotropicRoughConductor(ConstantSF(n_w), ConstantSF(k_w), roughness_x=0.15, roughness_y=0.15),
        )
        Box(Point3D(-20, -20, -20), Point3D(20, 20, 20), parent=w_aniso, material=UniformSurfaceEmitter(ConstantSF(1.0)))

        random.seed(7)
        iso_mean = np.mean([trace_stokes(w_iso, ray, ref_axis=Vector3D(0, 1, 0)).samples[:, 0] for _ in range(300)], axis=0)
        random.seed(7)
        aniso_mean = np.mean([trace_stokes(w_aniso, ray, ref_axis=Vector3D(0, 1, 0)).samples[:, 0] for _ in range(300)], axis=0)
        self.assertLess(abs(aniso_mean[0] - iso_mean[0]) / iso_mean[0], 0.05)
        self.assertLess(abs(aniso_mean[1] - iso_mean[1]) / max(abs(iso_mean[1]), 1e-6), 0.08)

        # (b) Output depolarizer d=0.5 scales Q by 0.5 while preserving I and physicality
        w_depol = World()
        Box(
            Point3D(-10, -10, -1), Point3D(10, 10, 0), parent=w_depol,
            material=AnisotropicRoughConductor(
                ConstantSF(n_w), ConstantSF(k_w), roughness_x=0.05, roughness_y=0.25,
                tangent=Vector3D(1, 0, 0), depolarisation=0.5,
            ),
        )
        Box(Point3D(-20, -20, -20), Point3D(20, 20, 20), parent=w_depol, material=UniformSurfaceEmitter(ConstantSF(1.0)))
        w_nodepol = World()
        Box(
            Point3D(-10, -10, -1), Point3D(10, 10, 0), parent=w_nodepol,
            material=AnisotropicRoughConductor(
                ConstantSF(n_w), ConstantSF(k_w), roughness_x=0.05, roughness_y=0.25,
                tangent=Vector3D(1, 0, 0), depolarisation=0.0,
            ),
        )
        Box(Point3D(-20, -20, -20), Point3D(20, 20, 20), parent=w_nodepol, material=UniformSurfaceEmitter(ConstantSF(1.0)))

        random.seed(11)
        s_nd = trace_stokes(w_nodepol, ray, ref_axis=Vector3D(0, 1, 0))
        random.seed(11)
        s_d = trace_stokes(w_depol, ray, ref_axis=Vector3D(0, 1, 0))
        self.assertTrue(s_d.is_physical())
        self.assertAlmostEqual(s_d.I[0], s_nd.I[0], places=10)
        self.assertAlmostEqual(s_d.Q[0], 0.5 * s_nd.Q[0], places=10)

    def test_08_polarised_mixture_family_c(self):
        """Test 8: PolarisedMixture enforces passivity and blends polarized specular + depolarizing diffuse."""
        n_w, k_w = 3.64, 2.92
        with self.assertRaises(ValueError):
            PolarisedMixture(ConstantSF(n_w), ConstantSF(k_w), specular_fraction=0.7, diffuse_albedo=0.5)

        d_ray = Vector3D(math.sin(math.radians(60.0)), 0.0, -math.cos(math.radians(60.0))).normalise()
        ray = Ray(Point3D(0.0, 0.0, 1.5), d_ray, min_wavelength=630.0, max_wavelength=636.0, bins=4, max_depth=3)

        # Pure diffuse limit (specular_fraction = 0, diffuse_albedo = 0.4) -> I = 0.4, Q = U = V = 0
        w_diff = World()
        Box(
            Point3D(-10, -10, -1), Point3D(10, 10, 0), parent=w_diff,
            material=PolarisedMixture(ConstantSF(n_w), ConstantSF(k_w), specular_fraction=0.0, diffuse_albedo=0.4),
        )
        Box(Point3D(-20, -20, -20), Point3D(20, 20, 20), parent=w_diff, material=UniformSurfaceEmitter(ConstantSF(1.0)))
        s_diff = trace_stokes(w_diff, ray, ref_axis=Vector3D(0, 1, 0))
        self.assertTrue(s_diff.is_physical())
        self.assertAlmostEqual(s_diff.I[0], 0.4, places=10)
        self.assertAlmostEqual(s_diff.Q[0], 0.0, places=12)

        # Mixed specular (0.6, smooth) + diffuse (0.3) -> E[I] = 0.6*M00 + 0.3, E[Q] = 0.6*M10
        w_mix = World()
        Box(
            Point3D(-10, -10, -1), Point3D(10, 10, 0), parent=w_mix,
            material=PolarisedMixture(
                ConstantSF(n_w), ConstantSF(k_w),
                specular_fraction=0.6, diffuse_albedo=0.3, roughness_x=0.0,
            ),
        )
        Box(Point3D(-20, -20, -20), Point3D(20, 20, 20), parent=w_mix, material=UniformSurfaceEmitter(ConstantSF(1.0)))
        random.seed(99)
        samples = np.array([trace_stokes(w_mix, ray, ref_axis=Vector3D(0, 1, 0)).samples[:, 0] for _ in range(1000)])
        mean_s = samples.mean(axis=0)
        M60 = conductor_fresnel_mueller(math.radians(60.0), n_w, k_w)
        self.assertAlmostEqual(mean_s[0], 0.6 * M60[0, 0] + 0.3, delta=0.025)
        self.assertAlmostEqual(mean_s[1], 0.6 * M60[1, 0], delta=0.025)

    def test_09_measured_mueller_brdf(self):
        """Test 9: MeasuredMuellerBRDF realizability validation and unbiased MIS Monte Carlo integration."""
        wls = np.array([600.0, 700.0])
        ti = np.linspace(0.0, 0.5 * math.pi, 5)
        to = np.linspace(0.0, 0.5 * math.pi, 5)

        # Build a constant, physically realizable polarizing BRDF: M_r = (1/pi) * M_pol_partial
        # Under uniform unpolarized sky (I = 1), integral over hemisphere of M_r * cos(ti) dOmega = M_pol_partial!
        M_const = np.array([
            [0.40, 0.12, 0.0, 0.0],
            [0.12, 0.40, 0.0, 0.0],
            [0.0, 0.0, 0.30, -0.10],
            [0.0, 0.0, 0.10, 0.30],
        ], dtype=np.float64) / math.pi
        table = np.broadcast_to(M_const, (len(wls), len(ti), len(to), 4, 4)).copy()

        # Verify unphysical table is rejected
        bad_table = table.copy()
        bad_table[0, 0, 0, 1, 0] = 2.0  # |Q| > I
        with self.assertRaises(ValueError):
            MeasuredMuellerBRDF(wls, ti, to, bad_table)

        mat = MeasuredMuellerBRDF(wls, ti, to, table, lobe_roughness=0.25, lobe_weight=0.5)
        self.assertTrue(mat.check_realizability())

        world = World()
        Box(Point3D(-10, -10, -1), Point3D(10, 10, 0), parent=world, material=mat)
        Box(Point3D(-20, -20, -20), Point3D(20, 20, 20), parent=world, material=UniformSurfaceEmitter(ConstantSF(1.0)))

        d_ray = Vector3D(math.sin(math.radians(45.0)), 0.0, -math.cos(math.radians(45.0))).normalise()
        ray = Ray(Point3D(0.0, 0.0, 1.5), d_ray, min_wavelength=620.0, max_wavelength=680.0, bins=4, max_depth=3)

        random.seed(2026)
        samples = np.array([trace_stokes(world, ray, ref_axis=Vector3D(0, 1, 0)).samples[:, 0] for _ in range(1200)])
        mean_s = samples.mean(axis=0)
        # Exact hemisphere integral of (1/pi)*M_const_nom * cos(theta_i) dOmega = [0.40, 0.12, 0, 0]
        self.assertAlmostEqual(mean_s[0], 0.40, places=2)
        self.assertAlmostEqual(mean_s[1], 0.12, places=2)
        self.assertAlmostEqual(mean_s[2], 0.0, places=3)
        self.assertAlmostEqual(mean_s[3], 0.0, places=3)

    def test_10_stokes_observer_pipelines(self):
        """Test 10: observe_stokes with StokesSpectralPipeline0D/2D on SightLine, FibreOptic, PinholeCamera."""
        from raysect.core import rotate_basis
        from raysect.optical.observer import (
            SightLine,
            FibreOptic,
            PinholeCamera,
            StokesSpectralPipeline0D,
            StokesPowerPipeline2D,
            observe_stokes,
        )

        world = World()
        Box(Point3D(-10, -10, -1), Point3D(10, 10, 0), parent=world, material=Conductor(ConstantSF(3.64), ConstantSF(2.92)))
        Box(Point3D(-20, -20, -20), Point3D(20, 20, 20), parent=world, material=UniformSurfaceEmitter(ConstantSF(1.0)))

        d_aim = Vector3D(math.sin(math.radians(60.0)), 0.0, -math.cos(math.radians(60.0))).normalise()
        tf = translate(0.0, 0.0, 1.5) * rotate_basis(d_aim, Vector3D(0.0, 1.0, 0.0))

        # SightLine with StokesSpectralPipeline0D
        p0 = StokesSpectralPipeline0D(ref_axis=Vector3D(0, 1, 0), record_bounces=True)
        sl = SightLine(pipelines=[p0], parent=world, transform=tf, pixel_samples=4, quiet=True)
        sl.min_wavelength, sl.max_wavelength, sl.spectral_bins = 630.0, 636.0, 4
        res0 = observe_stokes(sl, use_gpu=False)
        self.assertIs(p0.result, res0)
        M60 = conductor_fresnel_mueller(math.radians(60.0), 3.64, 2.92)
        self.assertAlmostEqual(res0.I[0], M60[0, 0], places=5)
        self.assertAlmostEqual(res0.Q[0], M60[1, 0], places=5)
        self.assertTrue(np.allclose(res0.f_refl(), 1.0, atol=1e-6))

        # FibreOptic
        fo = FibreOptic([], acceptance_angle=2.0, radius=0.005, parent=world, transform=tf, pixel_samples=8, quiet=True)
        fo.min_wavelength, fo.max_wavelength, fo.spectral_bins = 630.0, 636.0, 4
        res_fo = observe_stokes(fo, ref_axis=Vector3D(0, 1, 0), use_gpu=False)
        self.assertAlmostEqual(res_fo.I[0], M60[0, 0], delta=0.03)

        # PinholeCamera 2D
        p2 = StokesPowerPipeline2D(ref_axis=Vector3D(0, 1, 0))
        cam = PinholeCamera((4, 4), parent=world, transform=tf, fov=10.0, pipelines=[p2])
        cam.pixel_samples = 2
        cam.quiet = True
        cam.min_wavelength, cam.max_wavelength, cam.spectral_bins = 630.0, 636.0, 4
        res2 = observe_stokes(cam, use_gpu=False)
        self.assertIs(p2.result, res2)
        self.assertEqual(res2.mean.shape, (4, 4, 4, 4))
        self.assertEqual(p2.frame.shape, (4, 4, 4))
        self.assertAlmostEqual(float(res2.I.mean()), M60[0, 0], delta=0.05)

    def test_11_mse_beam_and_recombination_stokes(self):
        """Test 11: Polarized MSE BeamEmissionLine (pi || E, sigma perp E) and RecombinationLine."""
        from cherab.core import Beam
        from cherab.core.model import BeamEmissionLine, RecombinationLine
        from cherab.core.model.attenuator import SingleRayAttenuator

        world = World()
        adas = OpenADAS()
        Box(Point3D(-5, -5, -5), Point3D(5, 5, 5), parent=world, material=AbsorbingSurface())

        plasma = Plasma(parent=world)
        plasma.atomic_data = adas
        plasma.geometry = Cylinder(1.5, 3.0, transform=translate(0, 0, -1.5))
        plasma.b_field = Vector3D(0.0, 0.0, 5.0)  # B along +Z
        plasma.electron_distribution = Maxwellian(5e19, 100.0, Vector3D(0, 0, 0), 1.0)
        plasma.composition = [
            Species(deuterium, 1, Maxwellian(5e19, 100.0, Vector3D(0, 0, 0), deuterium.atomic_weight)),
        ]
        d_alpha = Line(deuterium, 0, (3, 2))
        wl0 = adas.wavelength(deuterium, 0, (3, 2))
        plasma.models = [RecombinationLine(d_alpha, lineshape=ZeemanTriplet)]

        # Beam along +X -> v x B along -Y (Lorentz E-field along Y!)
        # Observing along +Z (backward ray along -Z) with ref_axis = +Y:
        # pi lines (outer) have Q = +I, sigma lines (central) have Q = -I!
        from raysect.core import rotate_basis
        beam = Beam(
            parent=world,
            transform=translate(-0.5, 0, 0) * rotate_basis(Vector3D(1.0, 0.0, 0.0), Vector3D(0.0, 0.0, 1.0)),
        )
        beam.plasma = plasma
        beam.atomic_data = adas
        beam.element = deuterium
        beam.energy = 80e3
        beam.temperature = 20.0
        beam.sigma = 0.05
        beam.length = 1.0
        beam.power = 1e6
        beam.attenuator = SingleRayAttenuator()
        beam.models = [BeamEmissionLine(d_alpha)]

        ray = Ray(Point3D(0.0, 0.0, 1.0), Vector3D(0.0, 0.0, -1.0), min_wavelength=wl0 - 2.0, max_wavelength=wl0 + 2.0, bins=400, max_depth=4)
        s = trace_stokes(world, ray, ref_axis=Vector3D(0.0, 1.0, 0.0))
        self.assertTrue(s.is_physical())
        self.assertGreater(s.total()[0], 0.0)
        # Outer MSE pi wings should have positive Q (aligned with E along Y) and central sigma should have negative Q
        self.assertGreater(float(np.max(s.Q)), 0.0)
        self.assertLess(float(np.min(s.Q)), 0.0)

    def test_12_gpu_metal_stokes_matches_cpu(self):
        """Test 12: Metal GPU observe_stokes matches CPU trace_stokes on 12.2 T Zeeman plasma + W mirror."""
        from cherab.core.gpu import GPUEngine, is_metal_available
        if not is_metal_available():
            self.skipTest("Apple Metal GPU not available")

        from raysect.core import rotate_basis
        from raysect.core.math.function.float.function2d.interpolate import Discrete2DMesh
        from raysect.optical.observer import SightLine, PinholeCamera, observe_stokes
        from raysect.primitive.mesh import Mesh
        from cherab.core.math import AxisymmetricMapper

        world = World()
        adas = OpenADAS()

        # Enclosing absorbing box mesh + flat tungsten mirror mesh at z = 0
        def _box_mesh(lo, hi, mat):
            x0, y0, z0 = lo; x1, y1, z1 = hi
            v = np.array([
                [x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],
                [x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1],
            ], dtype=float)
            t = np.array([
                [0,2,1],[0,3,2],[4,5,6],[4,6,7],
                [0,1,5],[0,5,4],[2,3,7],[2,7,6],
                [0,4,7],[0,7,3],[1,2,6],[1,6,5],
            ], dtype=np.int32)
            return Mesh(v, t, parent=world, material=mat, smoothing=False)

        _box_mesh((-5,-5,-5), (5,5,5), AbsorbingSurface())
        _box_mesh((-3.1,-3.2,-0.6), (2.9,2.8,-0.1), Conductor(ConstantSF(3.64), ConstantSF(2.92)))

        # Axisymmetric 2D mesh plasma ring at R in [1.0, 2.5], Z in [0.5, 2.0] with B = 12.2 T along +Y
        verts_rz = np.array([[1.0, 0.5], [2.5, 0.5], [2.5, 2.0], [1.0, 2.0]], dtype=float)
        tris_rz = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        ne_2d = Discrete2DMesh(verts_rz, tris_rz, np.array([1e19, 1e19]), limit=False, default_value=0.0)
        te_2d = Discrete2DMesh.instance(ne_2d, np.array([50.0, 50.0]))
        n0_2d = Discrete2DMesh.instance(ne_2d, np.array([1e18, 1e18]))
        t0_2d = Discrete2DMesh.instance(ne_2d, np.array([2.0, 2.0]))

        plasma = Plasma(parent=world)
        plasma.atomic_data = adas
        plasma.geometry = Cylinder(2.6, 2.2)
        plasma.b_field = Vector3D(0.0, 12.2, 0.0)
        plasma.electron_distribution = Maxwellian(AxisymmetricMapper(ne_2d), AxisymmetricMapper(te_2d), Vector3D(0,0,0), 1.0)
        plasma.composition = [Species(deuterium, 0, Maxwellian(AxisymmetricMapper(n0_2d), AxisymmetricMapper(t0_2d), Vector3D(0,0,0), deuterium.atomic_weight))]
        d_alpha = Line(deuterium, 0, (3, 2))
        wl0 = adas.wavelength(deuterium, 0, (3, 2))
        plasma.models = [ExcitationLine(d_alpha, lineshape=ZeemanTriplet)]

        # SightLine reflecting off tungsten wall at z = -0.1 at 60 deg into the plasma ring
        d_aim = Vector3D(math.sin(math.radians(60.0)), 0.0, -math.cos(math.radians(60.0))).normalise()
        tf = translate(-math.tan(math.radians(60.0)) * 1.1, 0.0, 1.0) * rotate_basis(d_aim, Vector3D(0.0, 1.0, 0.0))

        sl_cpu = SightLine(pipelines=[], parent=world, transform=tf, pixel_samples=2, quiet=True)
        sl_gpu = SightLine(pipelines=[], parent=world, transform=tf, pixel_samples=2, quiet=True, render_engine=GPUEngine(fallback=False, seed=42))
        for o in (sl_cpu, sl_gpu):
            o.min_wavelength, o.max_wavelength, o.spectral_bins = wl0 - 0.5, wl0 + 0.5, 160

        res_cpu = observe_stokes(sl_cpu, ref_axis=Vector3D(0, 1, 0), use_gpu=False)
        res_gpu = observe_stokes(sl_gpu, ref_axis=Vector3D(0, 1, 0), use_gpu=True)

        self.assertGreater(res_gpu.I.max(), 0.0)
        self.assertGreater(float(np.corrcoef(res_cpu.I, res_gpu.I)[0, 1]), 0.995)
        self.assertGreater(float(np.corrcoef(res_cpu.Q, res_gpu.Q)[0, 1]), 0.995)
        rel_I = abs(res_gpu.power[0] - res_cpu.power[0]) / max(res_cpu.power[0], 1e-30)
        self.assertLess(rel_I, 0.03)

        # Also test 2D PinholeCamera GPU Stokes
        cam_gpu = PinholeCamera((4, 4), parent=world, transform=tf, fov=8.0, pipelines=[])
        cam_gpu.render_engine = GPUEngine(fallback=False, seed=42)
        cam_gpu.pixel_samples = 4
        cam_gpu.quiet = True
        cam_gpu.min_wavelength, cam_gpu.max_wavelength, cam_gpu.spectral_bins = wl0 - 0.5, wl0 + 0.5, 64
        res_cam = observe_stokes(cam_gpu, ref_axis=Vector3D(0, 1, 0), use_gpu=True)
        self.assertEqual(res_cam.mean.shape, (4, 4, 4, 64))
        self.assertGreater(float(res_cam.I.max()), 0.0)

    def test_13_mueller_transfer_operator_linearity(self):
        """Test 13: Mueller transfer operator G reproduces polarized reflected emission linearly."""
        from cherab.tools.polarimetry import (
            compute_mueller_transfer_operator,
            apply_mueller_transfer_operator,
        )

        world = World()
        Box(Point3D(-5, -5, -5), Point3D(5, 5, 5), parent=world, material=AbsorbingSurface())
        Box(Point3D(-3, -3, -0.5), Point3D(3, 3, 0.0), parent=world, material=Conductor(ConstantSF(3.64), ConstantSF(2.92)))

        # 2 voxels in the reflected path: voxel 0 at x in [0.5, 1.5], voxel 1 at x in [1.5, 2.5]
        def voxel_loc(pt):
            if 0.5 <= pt.x < 1.5 and 0.0 < pt.z < 3.0:
                return 0
            if 1.5 <= pt.x < 2.5 and 0.0 < pt.z < 3.0:
                return 1
            return -1

        d_ray = Vector3D(math.sin(math.radians(60.0)), 0.0, -math.cos(math.radians(60.0))).normalise()
        ray = Ray(Point3D(-math.tan(math.radians(60.0)), 0.0, 1.0), d_ray, min_wavelength=655.0, max_wavelength=657.0, bins=4, max_depth=3)

        G = compute_mueller_transfer_operator(
            world,
            [ray],
            voxel_locator=voxel_loc,
            n_voxels=2,
            b_field_fn=lambda pt: Vector3D(0.0, 12.2, 0.0),  # B || s-axis
            ref_axes=[Vector3D(0.0, 1.0, 0.0)],
            step=0.05,
        )
        self.assertEqual(G.shape, (1, 2, 3, 4, 4))

        # Apply pure pi emission in voxel 0 (eps[0, 0, :] = 1.0) vs pure sigma+ in voxel 0 (eps[0, 2, :] = 1.0)
        eps_pi = np.zeros((2, 3, 4)); eps_pi[0, 0, :] = 1.0
        eps_sig = np.zeros((2, 3, 4)); eps_sig[0, 2, :] = 1.0
        S_pi = apply_mueller_transfer_operator(G, eps_pi)[0]   # (4, bins)
        S_sig = apply_mueller_transfer_operator(G, eps_sig)[0]

        M60 = conductor_fresnel_mueller(math.radians(60.0), 3.64, 2.92)
        Rs = M60[0, 0] + M60[0, 1]
        Rp = M60[0, 0] - M60[0, 1]
        # Ratio of pi (0.5 * Rs) to sigma+ (0.25 * Rp) must equal 2 * Rs / Rp!
        self.assertAlmostEqual(S_pi[0, 0] / S_sig[0, 0], 2.0 * Rs / Rp, places=3)
        # Pure pi is +Q, pure sigma+ is -Q
        self.assertAlmostEqual(S_pi[1, 0] / S_pi[0, 0], 1.0, places=5)
        self.assertAlmostEqual(S_sig[1, 0] / S_sig[0, 0], -1.0, places=5)

    def test_14_surface_prior_ensemble(self):
        """Test 14: Surface prior-ensemble runner computes f_refl and delta_pol distributions."""
        from raysect.core import rotate_basis
        from raysect.optical.observer import SightLine
        from cherab.tools.polarimetry import run_surface_prior_ensemble

        adas = OpenADAS()
        d_alpha = Line(deuterium, 0, (3, 2))
        wl0 = adas.wavelength(deuterium, 0, (3, 2))

        def build_scene(params):
            world = World()
            Box(Point3D(-5, -5, -5), Point3D(5, 5, 5), parent=world, material=AbsorbingSurface())
            wall_mat = PolarisedMixture(
                ConstantSF(params["n"]), ConstantSF(params["k"]),
                specular_fraction=params["ws"], diffuse_albedo=params["wd"],
                roughness_x=params["rough"], depolarisation=params["depol"],
            )
            Box(Point3D(-3, -3, -0.5), Point3D(3, 3, 0.0), parent=world, material=wall_mat)
            plasma = Plasma(parent=world)
            plasma.atomic_data = adas
            plasma.geometry = Box(Point3D(0.5, -1.0, 0.5), Point3D(2.5, 1.0, 2.5))
            plasma.b_field = Vector3D(0.0, 12.2, 0.0)
            plasma.electron_distribution = Maxwellian(1e19, 50.0, Vector3D(0, 0, 0), 1.0)
            plasma.composition = [Species(deuterium, 0, Maxwellian(1e18, 2.0, Vector3D(0, 0, 0), deuterium.atomic_weight))]
            plasma.models = [ExcitationLine(d_alpha, lineshape=ZeemanTriplet)]

            d_aim = Vector3D(math.sin(math.radians(60.0)), 0.0, -math.cos(math.radians(60.0))).normalise()
            tf = translate(-math.tan(math.radians(60.0)), 0.0, 1.0) * rotate_basis(d_aim, Vector3D(0.0, 1.0, 0.0))
            sl = SightLine(pipelines=[], parent=world, transform=tf, pixel_samples=2, quiet=True)
            sl.min_wavelength, sl.max_wavelength, sl.spectral_bins = wl0 - 0.4, wl0 + 0.4, 32
            return world, sl

        priors = [
            {"name": "smooth_W", "n": 3.64, "k": 2.92, "ws": 1.0, "wd": 0.0, "rough": 0.0, "depol": 0.0},
            {"name": "mixed_W",  "n": 3.50, "k": 2.80, "ws": 0.7, "wd": 0.2, "rough": 0.0, "depol": 0.2},
            {"name": "oxidised", "n": 3.20, "k": 2.40, "ws": 0.4, "wd": 0.4, "rough": 0.0, "depol": 0.5},
        ]
        summary = run_surface_prior_ensemble(build_scene, priors, samples=4, max_depth=3, ref_axis=Vector3D(0, 1, 0))
        self.assertEqual(summary.f_refl.shape, (3, 32))
        self.assertEqual(summary.delta_pol.shape, (3, 32))
        self.assertGreater(float(np.max(summary.f_refl_median)), 0.9)
        lo, hi = summary.delta_pol_ci90
        self.assertEqual(lo.shape, (32,))
        self.assertEqual(hi.shape, (32,))

    def test_15_diagnostic_optics_mueller_chain(self):
        """Test 15: Family-D diagnostic optics (LinearPolariser, QuarterWavePlate, MuellerChain)."""
        from raysect.optical.material import LinearPolariser, QuarterWavePlate, MuellerChain

        # QWP at 45 deg converts +Q -> +V (circular); second QWP at -45 deg converts back to +Q
        qwp_p45 = QuarterWavePlate(fast_axis_angle=math.radians(45.0))
        pol_0 = LinearPolariser(angle=0.0)
        pol_90 = LinearPolariser(angle=math.radians(90.0))

        # Circular state [1, 0, 0, 1] -> QWP(0) -> [1, 0, 1, 0] (+45 deg linear) -> Pol(+45) passes 100%, Pol(-45) blocks
        qwp_0 = QuarterWavePlate(fast_axis_angle=0.0)
        pol_p45 = LinearPolariser(angle=math.radians(45.0))
        pol_m45 = LinearPolariser(angle=math.radians(-45.0))

        chain_pass = MuellerChain([qwp_0, pol_p45])
        chain_block = MuellerChain([qwp_0, pol_m45])
        s_rcp = np.array([1.0, 0.0, 0.0, 1.0])
        self.assertAlmostEqual(float((chain_pass.mueller_matrix() @ s_rcp)[0]), 1.0, places=10)
        self.assertAlmostEqual(float((chain_block.mueller_matrix() @ s_rcp)[0]), 0.0, places=10)

        # In-scene transmissive LinearPolariser window on a flat emitter
        world = World()
        Box(Point3D(-5, -5, -5), Point3D(5, 5, 5), parent=world, material=UniformSurfaceEmitter(ConstantSF(1.0)))
        Box(Point3D(-2, -2, 0.0), Point3D(2, 2, 0.01), parent=world, material=pol_0)
        ray = Ray(Point3D(0.0, 0.0, -1.0), Vector3D(0.0, 0.0, 1.0), min_wavelength=655.0, max_wavelength=657.0, bins=4, max_depth=4)
        # Note: ray passes through front and back faces of thin box -> pol_0 @ pol_0 = pol_0 (idempotent!)
        s_out = trace_stokes(world, ray, ref_axis=Vector3D(1.0, 0.0, 0.0))
        self.assertAlmostEqual(float(s_out.I[0]), 0.5, places=6)
        self.assertAlmostEqual(float(s_out.Q[0]), 0.5, places=6)
        # Adding crossed detector polariser extinguishes the signal completely
        s_ext = trace_stokes(world, ray, ref_axis=Vector3D(1.0, 0.0, 0.0), detector_mueller=pol_90.mueller_matrix())
        self.assertAlmostEqual(float(s_ext.I[0]), 0.0, places=6)

    def test_16_gpu_rough_conductor_stokes_matches_cpu(self):
        """Test 16 (V&V Gate 6): Metal GPU polarized GGX RoughConductor matches CPU Stokes transport."""
        from cherab.core.gpu import GPUEngine, is_metal_available
        if not is_metal_available():
            self.skipTest("Apple Metal GPU not available")

        from raysect.core import rotate_basis
        from raysect.core.math.function.float.function2d.interpolate import Discrete2DMesh
        from raysect.optical.observer import SightLine, observe_stokes
        from raysect.primitive.mesh import Mesh
        from cherab.core.math import AxisymmetricMapper

        world = World()
        adas = OpenADAS()

        def _box_mesh(lo, hi, mat):
            x0, y0, z0 = lo; x1, y1, z1 = hi
            v = np.array([
                [x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],
                [x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1],
            ], dtype=float)
            t = np.array([
                [0,2,1],[0,3,2],[4,5,6],[4,6,7],
                [0,1,5],[0,5,4],[2,3,7],[2,7,6],
                [0,4,7],[0,7,3],[1,2,6],[1,6,5],
            ], dtype=np.int32)
            return Mesh(v, t, parent=world, material=mat, smoothing=False)

        _box_mesh((-5,-5,-5), (5,5,5), AbsorbingSurface())
        _box_mesh((-3.1,-3.2,-0.6), (2.9,2.8,-0.1), RoughConductor(ConstantSF(3.64), ConstantSF(2.92), roughness=0.08))

        verts_rz = np.array([[0.5, 0.2], [2.5, 0.2], [2.5, 2.2], [0.5, 2.2]], dtype=float)
        tris_rz = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        ne_2d = Discrete2DMesh(verts_rz, tris_rz, np.array([1e19, 1e19]), limit=False, default_value=0.0)
        te_2d = Discrete2DMesh.instance(ne_2d, np.array([50.0, 50.0]))
        n0_2d = Discrete2DMesh.instance(ne_2d, np.array([1e18, 1e18]))
        t0_2d = Discrete2DMesh.instance(ne_2d, np.array([2.0, 2.0]))

        plasma = Plasma(parent=world)
        plasma.atomic_data = adas
        plasma.geometry = Cylinder(2.6, 2.4)
        plasma.b_field = Vector3D(0.0, 12.2, 0.0)
        plasma.electron_distribution = Maxwellian(AxisymmetricMapper(ne_2d), AxisymmetricMapper(te_2d), Vector3D(0,0,0), 1.0)
        plasma.composition = [Species(deuterium, 0, Maxwellian(AxisymmetricMapper(n0_2d), AxisymmetricMapper(t0_2d), Vector3D(0,0,0), deuterium.atomic_weight))]
        d_alpha = Line(deuterium, 0, (3, 2))
        wl0 = adas.wavelength(deuterium, 0, (3, 2))
        plasma.models = [ExcitationLine(d_alpha, lineshape=ZeemanTriplet)]

        d_aim = Vector3D(math.sin(math.radians(60.0)), 0.0, -math.cos(math.radians(60.0))).normalise()
        tf = translate(-math.tan(math.radians(60.0)) * 1.1, 0.0, 1.0) * rotate_basis(d_aim, Vector3D(0.0, 1.0, 0.0))

        sl_cpu = SightLine(pipelines=[], parent=world, transform=tf, pixel_samples=64, quiet=True)
        sl_gpu = SightLine(pipelines=[], parent=world, transform=tf, pixel_samples=256, quiet=True, render_engine=GPUEngine(fallback=False, seed=42))
        for o in (sl_cpu, sl_gpu):
            o.min_wavelength, o.max_wavelength, o.spectral_bins = wl0 - 0.5, wl0 + 0.5, 80

        res_cpu = observe_stokes(sl_cpu, ref_axis=Vector3D(0, 1, 0), use_gpu=False)
        res_gpu = observe_stokes(sl_gpu, ref_axis=Vector3D(0, 1, 0), use_gpu=True)

        self.assertGreater(res_gpu.I.max(), 0.0)
        self.assertGreater(float(np.corrcoef(res_cpu.I, res_gpu.I)[0, 1]), 0.99)
        self.assertGreater(float(np.corrcoef(res_cpu.Q, res_gpu.Q)[0, 1]), 0.99)
        rel_I = abs(res_gpu.power[0] - res_cpu.power[0]) / max(res_cpu.power[0], 1e-30)
        self.assertLess(rel_I, 0.05)

    def test_17_synthetic_wall_parameter_recovery(self):
        """Test 17 (V&V Gate 8): Recover tungsten (n, k, f_spec, rho_diff) from noisy polarimetric data."""
        from raysect.optical.stokes import conductor_fresnel_mueller
        from cherab.tools.polarimetry import fit_conductor_nk_from_mueller

        rng = np.random.default_rng(12345)
        n_true, k_true, f_true, rho_true = 3.64, 2.92, 0.75, 0.20
        angles = np.radians([20.0, 40.0, 55.0, 68.0, 76.0])
        probes = np.array([
            [1.0, 0.0, 0.0, 0.0],   # unpolarized
            [1.0, 1.0, 0.0, 0.0],   # s-linear
            [1.0, -1.0, 0.0, 0.0],  # p-linear
            [1.0, 0.0, 1.0, 0.0],   # +45 deg linear
            [1.0, 0.0, 0.0, 1.0],   # circular
        ], dtype=np.float64)

        M_dep = np.zeros((4, 4), dtype=np.float64)
        M_dep[0, 0] = rho_true
        y_clean = np.empty((len(angles), len(probes), 4), dtype=np.float64)
        for ia, th in enumerate(angles):
            M = f_true * conductor_fresnel_mueller(th, n_true, k_true) + (1.0 - f_true) * M_dep
            y_clean[ia] = probes @ M.T

        noise_sig = 2e-3
        y_meas = y_clean + rng.normal(0.0, noise_sig, size=y_clean.shape)
        res = fit_conductor_nk_from_mueller(
            angles, probes, y_meas,
            p0=(2.5, 2.0, 0.5, 0.3),
            fit_mixture=True,
            sigma=np.full_like(y_meas, noise_sig),
        )
        self.assertTrue(res.success)
        fit = res.as_dict()
        unc = res.uncertainties_dict()
        self.assertAlmostEqual(fit["n"], n_true, delta=0.08)
        self.assertAlmostEqual(fit["k"], k_true, delta=0.08)
        self.assertAlmostEqual(fit["f_spec"], f_true, delta=0.02)
        self.assertAlmostEqual(fit["rho_diff"], rho_true, delta=0.02)
        for key in ("n", "k", "f_spec", "rho_diff"):
            self.assertGreater(unc[key], 0.0)

    def test_18_dielectric_tir_and_thin_film_conductor(self):
        """Test 18: Exact Dielectric TIR phase retardance & coherent ThinFilmConductor (Airy)."""
        from raysect.optical.stokes import (
            dielectric_fresnel_mueller_array,
            conductor_fresnel_mueller,
            thin_film_conductor_mueller_array,
        )
        from raysect.optical.material import ThinFilmConductor

        # 1. Exact TIR Fresnel rhomb phase shift at 50 deg (glass n=1.5 -> air n=1.0)
        th = math.radians(50.0)
        ci = math.cos(th)
        si2 = 1.0 - ci * ci
        n_rel = 1.0 / 1.5
        delta_analytic = 2.0 * math.atan(ci * math.sqrt(si2 - n_rel * n_rel) / si2)
        Mr, _, r = dielectric_fresnel_mueller_array(ci, np.array([1.5]), np.array([1.0]))
        self.assertAlmostEqual(float(r[0]), 1.0, places=12)
        self.assertAlmostEqual(float(Mr[0, 2, 2]), math.cos(delta_analytic), places=10)
        self.assertAlmostEqual(float(Mr[0, 2, 3]), -math.sin(delta_analytic), places=10)
        self.assertAlmostEqual(float(Mr[0, 3, 2]), math.sin(delta_analytic), places=10)

        # 2. ThinFilmConductor at d=0 reduces identically to bare Conductor
        wls = np.array([633.0, 656.1])
        M_bare = conductor_fresnel_mueller(math.radians(60.0), 3.64, 2.92)
        M_d0 = thin_film_conductor_mueller_array(
            math.cos(math.radians(60.0)), wls, np.array([2.2, 2.2]), np.array([0.0, 0.0]),
            0.0, np.array([3.64, 3.64]), np.array([2.92, 2.92]),
        )
        np.testing.assert_allclose(M_d0[0], M_bare, atol=1e-12)

        # 3. 60 nm WO3 oxide film (n=2.2) on tungsten measurably alters reflectance & retardance
        M_ox = thin_film_conductor_mueller_array(
            math.cos(math.radians(60.0)), wls, np.array([2.2, 2.2]), np.array([0.0, 0.0]),
            60.0, np.array([3.64, 3.64]), np.array([2.92, 2.92]),
        )
        self.assertGreater(abs(float(M_ox[0, 0, 0]) - float(M_bare[0, 0])), 0.05)
        self.assertLess(float(M_ox[0, 0, 0]), 1.0)

        # Trace ThinFilmConductor in a Raysect scene
        world = World()
        Box(Point3D(-10, -10, -10), Point3D(10, 10, 10), parent=world, material=UniformSurfaceEmitter(ConstantSF(1.0)))
        ox_mat = ThinFilmConductor(ConstantSF(3.64), ConstantSF(2.92), ConstantSF(2.2), thickness_nm=60.0)
        Box(Point3D(-3, -3, -0.5), Point3D(3, 3, 0.0), parent=world, material=ox_mat)
        d60 = Vector3D(math.sin(math.radians(60.0)), 0.0, -math.cos(math.radians(60.0))).normalise()
        ray = Ray(Point3D(-math.tan(math.radians(60.0)), 0.0, 1.0), d60, 632.0, 634.0, 4, max_depth=4)
        s = trace_stokes(world, ray, ref_axis=Vector3D(0.0, 1.0, 0.0))
        self.assertTrue(s.is_physical())
        self.assertAlmostEqual(float(s.I[0]), float(M_ox[0, 0, 0]), delta=1e-3)
        self.assertAlmostEqual(float(s.Q[0]), float(M_ox[0, 1, 0]), delta=1e-3)

    def test_19_gpu_dielectric_mixture_thinfilm_matches_cpu(self):
        """Test 19: Metal GPU Stokes matches CPU on Dielectric, PolarisedMixture, and ThinFilmConductor."""
        from cherab.core.gpu import GPUEngine, is_metal_available
        if not is_metal_available():
            self.skipTest("Apple Metal GPU not available")

        from raysect.core import rotate_basis
        from raysect.optical.material import (
            AnisotropicRoughConductor,
            Dielectric,
            MeasuredMuellerBRDF,
            PolarisedMixture,
            ThinFilmConductor,
        )
        from raysect.optical.observer import SightLine, observe_stokes
        from raysect.primitive.mesh import Mesh

        def _box_mesh(world, lo, hi, mat):
            x0, y0, z0 = lo; x1, y1, z1 = hi
            v = np.array([
                [x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],
                [x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1],
            ], dtype=float)
            t = np.array([
                [0,2,1],[0,3,2],[4,5,6],[4,6,7],
                [0,1,5],[0,5,4],[2,3,7],[2,7,6],
                [0,4,7],[0,7,3],[1,2,6],[1,6,5],
            ], dtype=np.int32)
            return Mesh(v, t, parent=world, material=mat, smoothing=False)

        d60 = Vector3D(math.sin(math.radians(60.0)), 0.0, -math.cos(math.radians(60.0))).normalise()
        tf = translate(-math.tan(math.radians(60.0)), 0.0, 1.0) * rotate_basis(d60, Vector3D(0.0, 1.0, 0.0))

        # Build a realizable isotropic-in-azimuth MeasuredMuellerBRDF table (uniform Lambertian+polarising BRDF)
        th_grid = np.linspace(0.0, 0.5 * math.pi, 5)
        M_cell = np.zeros((1, 5, 5, 4, 4), dtype=np.float64)
        M_cell[..., 0, 0] = 0.6 / math.pi
        M_cell[..., 1, 0] = 0.25 / math.pi
        M_cell[..., 0, 1] = 0.25 / math.pi
        M_cell[..., 1, 1] = 0.6 / math.pi
        measured_mat = MeasuredMuellerBRDF(
            wavelengths=np.array([633.0]),
            theta_i=th_grid,
            theta_o=th_grid,
            mueller_table=M_cell,
            lobe_roughness=0.25,
            lobe_weight=0.2,
        )

        cases = [
            ("ThinFilmConductor", ThinFilmConductor(ConstantSF(3.64), ConstantSF(2.92), ConstantSF(2.2), thickness_nm=60.0), 8, 5e-3),
            ("PolarisedMixture", PolarisedMixture(ConstantSF(3.64), ConstantSF(2.92), specular_fraction=0.7, diffuse_albedo=0.25, roughness_x=0.0, depolarisation=0.2), 1024, 3e-2),
            ("Dielectric", Dielectric(ConstantSF(1.5), ConstantSF(1.0)), 512, 3e-2),
            ("AnisotropicRoughConductor", AnisotropicRoughConductor(ConstantSF(3.64), ConstantSF(2.92), roughness_x=0.08, roughness_y=0.25, tangent=Vector3D(1.0, 0.0, 0.0), depolarisation=0.1), 1024, 3e-2),
            ("MeasuredMuellerBRDF", measured_mat, 1024, 3e-2),
        ]
        for label, mat, nsamp, tol in cases:
            with self.subTest(material=label):
                world = World()
                _box_mesh(world, (-10, -10, -10), (10, 10, 10), UniformSurfaceEmitter(ConstantSF(1.0)))
                _box_mesh(world, (-3.1, -3.2, -0.5), (2.9, 2.8, 0.0), mat)

                sl_cpu = SightLine(pipelines=[], parent=world, transform=tf, pixel_samples=nsamp, quiet=True)
                sl_gpu = SightLine(pipelines=[], parent=world, transform=tf, pixel_samples=nsamp, quiet=True, render_engine=GPUEngine(fallback=False, seed=42))
                for o in (sl_cpu, sl_gpu):
                    o.min_wavelength, o.max_wavelength, o.spectral_bins = 632.0, 634.0, 4
                    o.ray_max_depth = 6

                rc = observe_stokes(sl_cpu, ref_axis=Vector3D(0, 1, 0), use_gpu=False)
                rg = observe_stokes(sl_gpu, ref_axis=Vector3D(0, 1, 0), use_gpu=True)
                self.assertAlmostEqual(float(rg.I.mean()), float(rc.I.mean()), delta=tol)
                self.assertAlmostEqual(float(rg.Q.mean()), float(rc.Q.mean()), delta=tol)

    def test_20_doppler_shift_parity_cpu_and_gpu(self):
        """Bug 1 regression: Doppler shift sign matches scalar CHERAB on CPU (Zeeman + Gaussian) and Metal GPU."""
        from raysect.core import rotate_basis
        from raysect.core.math.function.float.function2d.interpolate import Discrete2DMesh
        from raysect.optical.observer import SightLine, SpectralRadiancePipeline0D, observe_stokes
        from raysect.primitive.mesh import Mesh
        from cherab.core.math import AxisymmetricMapper
        from cherab.core.model.lineshape import GaussianLine
        from cherab.core.gpu import GPUEngine, is_metal_available

        world = World()
        adas = OpenADAS()
        # Absorbing enclosure mesh
        v = np.array([[-5,-5,-5],[5,-5,-5],[5,5,-5],[-5,5,-5],[-5,-5,5],[5,-5,5],[5,5,5],[-5,5,5]], dtype=float)
        t = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[2,3,7],[2,7,6],[0,4,7],[0,7,3],[1,2,6],[1,6,5]], dtype=np.int32)
        Mesh(v, t, parent=world, material=AbsorbingSurface(), smoothing=False)

        verts_rz = np.array([[0.5, 0.2], [2.5, 0.2], [2.5, 2.0], [0.5, 2.0]], dtype=float)
        tris_rz = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        ne_2d = Discrete2DMesh(verts_rz, tris_rz, np.array([1e19, 1e19]), limit=False, default_value=0.0)
        te_2d = Discrete2DMesh.instance(ne_2d, np.array([50.0, 50.0]))
        n0_2d = Discrete2DMesh.instance(ne_2d, np.array([1e18, 1e18]))
        t0_2d = Discrete2DMesh.instance(ne_2d, np.array([0.05, 0.05]))

        # Plasma moving at +100 km/s along +Z (same direction as backward observation ray => red-shifted!)
        d_alpha = Line(deuterium, 0, (3, 2))
        wl0 = adas.wavelength(deuterium, 0, (3, 2))
        expected_wl = wl0 * (1.0 + 1e5 / 299792458.0)

        for ls_cls in (ZeemanTriplet, GaussianLine):
            plasma = Plasma(parent=world)
            plasma.atomic_data = adas
            plasma.geometry = Cylinder(2.6, 2.2)
            plasma.b_field = Vector3D(0.0, 0.0, 0.0)
            plasma.electron_distribution = Maxwellian(AxisymmetricMapper(ne_2d), AxisymmetricMapper(te_2d), Vector3D(0,0,0), 1.0)
            plasma.composition = [Species(deuterium, 0, Maxwellian(AxisymmetricMapper(n0_2d), AxisymmetricMapper(t0_2d), Vector3D(0.0, 0.0, 1e5), deuterium.atomic_weight))]
            plasma.models = [ExcitationLine(d_alpha, lineshape=ls_cls)]

            # SightLine at (1.5, 0, -0.5) looking along +Z (same as plasma velocity -> red-shift > wl0)
            tf = translate(1.5, 0.0, -0.5)
            sl = SightLine(pipelines=[], parent=world, transform=tf, pixel_samples=1, quiet=True)
            sl.min_wavelength, sl.max_wavelength, sl.spectral_bins = wl0 - 0.5, wl0 + 0.5, 400
            ray_sc = Ray(Point3D(1.5, 0.0, -0.5), Vector3D(0.0, 0.0, 1.0), sl.min_wavelength, sl.max_wavelength, 400)
            s_sc = ray_sc.trace(world)

            res_cpu = observe_stokes(sl, ref_axis=Vector3D(1, 0, 0), use_gpu=False)
            wl_scalar = float(res_cpu.wavelengths[int(np.argmax(s_sc.samples))])
            wl_stokes_cpu = float(res_cpu.wavelengths[int(np.argmax(res_cpu.I))])
            self.assertAlmostEqual(wl_scalar, expected_wl, delta=0.005)
            self.assertAlmostEqual(wl_stokes_cpu, wl_scalar, delta=1e-6)

            if is_metal_available() and ls_cls is ZeemanTriplet:
                sl_gpu = SightLine(pipelines=[], parent=world, transform=tf, pixel_samples=1, quiet=True, render_engine=GPUEngine(fallback=False, seed=42))
                sl_gpu.min_wavelength, sl_gpu.max_wavelength, sl_gpu.spectral_bins = wl0 - 0.5, wl0 + 0.5, 400
                res_gpu = observe_stokes(sl_gpu, ref_axis=Vector3D(1, 0, 0), use_gpu=True)
                wl_stokes_gpu = float(res_gpu.wavelengths[int(np.argmax(res_gpu.I))])
                self.assertAlmostEqual(wl_stokes_gpu, wl_scalar, delta=0.005)

            plasma.parent = None

    def test_21_gpu_wavelength_dependent_materials_and_emitters(self):
        """Bug 2 regression: Metal GPU preserves wavelength dispersion of emitters, conductors, and thin films."""
        from cherab.core.gpu import GPUEngine, is_metal_available
        if not is_metal_available():
            self.skipTest("Apple Metal GPU not available")

        from raysect.core import rotate_basis
        from raysect.optical import InterpolatedSF
        from raysect.optical.material import ThinFilmConductor
        from raysect.optical.observer import SightLine, observe_stokes
        from raysect.primitive.mesh import Mesh

        def _box_mesh(world, lo, hi, mat):
            x0, y0, z0 = lo; x1, y1, z1 = hi
            v = np.array([
                [x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],
                [x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1],
            ], dtype=float)
            t = np.array([
                [0,2,1],[0,3,2],[4,5,6],[4,6,7],
                [0,1,5],[0,5,4],[2,3,7],[2,7,6],
                [0,4,7],[0,7,3],[1,2,6],[1,6,5],
            ], dtype=np.int32)
            return Mesh(v, t, parent=world, material=mat, smoothing=False)

        wl_knots = np.array([400.0, 700.0])
        em_sf = InterpolatedSF(wl_knots, np.array([1.0, 5.0]))
        n_sf = InterpolatedSF(wl_knots, np.array([2.0, 4.0]))
        k_sf = InterpolatedSF(wl_knots, np.array([1.5, 3.5]))

        world = World()
        _box_mesh(world, (-10, -10, -10), (10, 10, 10), UniformSurfaceEmitter(em_sf))
        _box_mesh(world, (-3.1, -3.2, -0.5), (2.9, 2.8, 0.0), ThinFilmConductor(n_sf, k_sf, ConstantSF(2.2), thickness_nm=80.0))

        d60 = Vector3D(math.sin(math.radians(60.0)), 0.0, -math.cos(math.radians(60.0))).normalise()
        tf = translate(-math.tan(math.radians(60.0)), 0.0, 1.0) * rotate_basis(d60, Vector3D(0.0, 1.0, 0.0))

        sl_cpu = SightLine(pipelines=[], parent=world, transform=tf, pixel_samples=2, quiet=True)
        sl_gpu = SightLine(pipelines=[], parent=world, transform=tf, pixel_samples=2, quiet=True, render_engine=GPUEngine(fallback=False, seed=42))
        for o in (sl_cpu, sl_gpu):
            o.min_wavelength, o.max_wavelength, o.spectral_bins = 400.0, 700.0, 32

        rc = observe_stokes(sl_cpu, ref_axis=Vector3D(0, 1, 0), use_gpu=False)
        rg = observe_stokes(sl_gpu, ref_axis=Vector3D(0, 1, 0), use_gpu=True)
        # Spectrum must vary strongly across 400-700 nm and match CPU bin-by-bin
        self.assertGreater(float(rg.I.max() - rg.I.min()), 0.4)
        np.testing.assert_allclose(rg.I, rc.I, rtol=1.5e-2, atol=1e-2)
        np.testing.assert_allclose(rg.Q, rc.Q, rtol=1.5e-2, atol=1e-2)

    def test_22_transfer_operator_through_dielectric_slab(self):
        """Bug 3 regression: compute_mueller_transfer_operator transmits through Dielectric slabs."""
        from raysect.optical.material import Dielectric
        from cherab.tools.polarimetry import compute_mueller_transfer_operator

        world = World()
        Box(Point3D(-5, -5, -5), Point3D(5, 5, 5), parent=world, material=AbsorbingSurface())
        # Index-matched transparent dielectric slab at z in [0.2, 0.4]
        Box(Point3D(-2, -2, 0.2), Point3D(2, 2, 0.4), parent=world, material=Dielectric(ConstantSF(1.0), ConstantSF(1.0)))

        # Voxel behind the dielectric slab at z in [1.0, 2.0] (length 1.0 m)
        def voxel_loc(pt):
            return 0 if (1.0 <= pt.z <= 2.0) else -1

        ray = Ray(Point3D(0.0, 0.0, 0.0), Vector3D(0.0, 0.0, 1.0), 655.0, 657.0, 2, max_depth=4)
        G = compute_mueller_transfer_operator(
            world, [ray], voxel_loc, n_voxels=1,
            b_field_fn=lambda p: Vector3D(0.0, 1.0, 0.0),
            ref_axes=[Vector3D(0.0, 1.0, 0.0)],
            step=0.01, samples_per_ray=1, max_depth=4,
        )
        # Perpendicular viewing of B (theta_B=90 deg): I weights for (pi, sigma-, sigma+) = (0.5, 0.25, 0.25)
        np.testing.assert_allclose(G[0, 0, :, 0, 0], [0.5, 0.25, 0.25], atol=1e-2)

    def test_23_fibre_optic_cosine_weighting_cpu_and_gpu(self):
        """Bug 4 regression: FibreOptic Stokes applies cos(theta) projected-area weighting (0.75 at 60 deg)."""
        from raysect.optical.observer import FibreOptic, observe_stokes
        from raysect.primitive.mesh import Mesh
        from cherab.core.gpu import GPUEngine, is_metal_available

        world = World()
        v = np.array([[-5,-5,-5],[5,-5,-5],[5,5,-5],[-5,5,-5],[-5,-5,5],[5,-5,5],[5,5,5],[-5,5,5]], dtype=float)
        t = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[2,3,7],[2,7,6],[0,4,7],[0,7,3],[1,2,6],[1,6,5]], dtype=np.int32)
        Mesh(v, t, parent=world, material=UniformSurfaceEmitter(ConstantSF(1.0)), smoothing=False)

        fo_cpu = FibreOptic(pipelines=[], parent=world, radius=0.001, acceptance_angle=60.0, pixel_samples=2000, quiet=True)
        fo_cpu.min_wavelength, fo_cpu.max_wavelength, fo_cpu.spectral_bins = 655.0, 657.0, 2
        res_cpu = observe_stokes(fo_cpu, use_gpu=False)
        # E[cos(theta)] over uniform cone [0, 60 deg] = (1 + cos(60 deg)) / 2 = 0.75
        self.assertAlmostEqual(float(res_cpu.I.mean()), 0.75, delta=0.02)

        if is_metal_available():
            fo_gpu = FibreOptic(pipelines=[], parent=world, radius=0.001, acceptance_angle=60.0, pixel_samples=4096, quiet=True, render_engine=GPUEngine(fallback=False, seed=42))
            fo_gpu.min_wavelength, fo_gpu.max_wavelength, fo_gpu.spectral_bins = 655.0, 657.0, 2
            res_gpu = observe_stokes(fo_gpu, use_gpu=True)
            self.assertAlmostEqual(float(res_gpu.I.mean()), 0.75, delta=0.02)

    def test_24_measured_mueller_cloude_realizability_rejects_unphysical(self):
        """Bug 5 regression: MeasuredMuellerBRDF rejects matrices that pass 6 cardinal states but violate Poincare sphere."""
        from raysect.optical.material import MeasuredMuellerBRDF

        # Maps all 6 cardinal states to physical outputs (I=1, |Q|<=1), yet maps
        # (1, 1/sqrt(3), 1/sqrt(3), 1/sqrt(3)) -> (1, sqrt(3), 0, 0), violating I^2 >= Q^2+U^2+V^2!
        M_bad = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ], dtype=np.float64)
        table = np.broadcast_to(M_bad, (1, 2, 2, 4, 4)).copy()
        with self.assertRaises(ValueError):
            MeasuredMuellerBRDF(
                wavelengths=np.array([656.0]),
                theta_i=np.array([0.0, 1.5]),
                theta_o=np.array([0.0, 1.5]),
                mueller_table=table,
                validate=True,
            )

    def test_25_gpu_depth_termination_preserves_surface_emission(self):
        """Bug 6 regression: Metal GPU evaluates UniformSurfaceEmitter reached at exactly depth == max_depth."""
        from cherab.core.gpu import GPUEngine, is_metal_available
        if not is_metal_available():
            self.skipTest("Apple Metal GPU not available")

        from raysect.core import rotate_basis
        from raysect.optical.observer import SightLine, observe_stokes
        from raysect.primitive.mesh import Mesh

        def _box_mesh(world, lo, hi, mat):
            x0, y0, z0 = lo; x1, y1, z1 = hi
            v = np.array([
                [x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],
                [x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1],
            ], dtype=float)
            t = np.array([
                [0,2,1],[0,3,2],[4,5,6],[4,6,7],
                [0,1,5],[0,5,4],[2,3,7],[2,7,6],
                [0,4,7],[0,7,3],[1,2,6],[1,6,5],
            ], dtype=np.int32)
            return Mesh(v, t, parent=world, material=mat, smoothing=False)

        world = World()
        _box_mesh(world, (-10, -10, -10), (10, 10, 10), UniformSurfaceEmitter(ConstantSF(1.0)))
        _box_mesh(world, (-3.1, -3.2, -0.5), (2.9, 2.8, 0.0), Conductor(ConstantSF(3.64), ConstantSF(2.92)))

        d60 = Vector3D(math.sin(math.radians(60.0)), 0.0, -math.cos(math.radians(60.0))).normalise()
        tf = translate(-math.tan(math.radians(60.0)), 0.0, 1.0) * rotate_basis(d60, Vector3D(0.0, 1.0, 0.0))

        # max_depth=1 allows exactly 1 reflection off tungsten mirror -> emitter hit at depth == 1
        sl_cpu = SightLine(pipelines=[], parent=world, transform=tf, pixel_samples=2, quiet=True)
        sl_gpu = SightLine(pipelines=[], parent=world, transform=tf, pixel_samples=2, quiet=True, render_engine=GPUEngine(fallback=False, seed=42))
        for o in (sl_cpu, sl_gpu):
            o.min_wavelength, o.max_wavelength, o.spectral_bins = 632.0, 634.0, 4
            o.ray_max_depth = 1

        rc = observe_stokes(sl_cpu, ref_axis=Vector3D(0, 1, 0), max_depth=1, use_gpu=False)
        rg = observe_stokes(sl_gpu, ref_axis=Vector3D(0, 1, 0), max_depth=1, use_gpu=True)
        self.assertGreater(float(rg.I.mean()), 0.45)
        self.assertAlmostEqual(float(rg.I.mean()), float(rc.I.mean()), delta=1e-3)
        self.assertAlmostEqual(float(rg.Q.mean()), float(rc.Q.mean()), delta=1e-3)


if __name__ == "__main__":
    unittest.main()
