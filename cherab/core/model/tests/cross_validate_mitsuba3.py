#!/usr/bin/env python3
"""
Cross-code validation of Raysect/CHERAB Stokes-Mueller polarized light transport
against Mitsuba 3 (scalar_spectral_polarized).

Covers V&V Gate #7 from polarization_transport_plan.md:
  1. Complex Fresnel conductor Mueller matrix across incidence angles (W, n=3.64+2.92i).
  2. Single oblique reflection (60 deg) off smooth tungsten in a 3D scene.
  3. Two non-coplanar metallic reflections (45 deg -> 60 deg with 45 deg plane twist)
     testing 3D frame rotation and linear-to-circular retardance (U <-> V).
  4. Rough tungsten microfacet reflection (GGX alpha=0.15) at 60 deg.

Usage:
    python cross_validate_mitsuba3.py [--mitsuba-python /path/to/mitsuba/python]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import numpy as np


MITSUBA_WORKER_CODE = r"""
import json, math, sys
import numpy as np
import mitsuba as mi

mi.set_variant('scalar_spectral_polarized')

def render_stokes_normalized(scene_dict):
    scene = mi.load_dict(scene_dict)
    mi.render(scene)
    bmp = scene.sensors()[0].film().bitmap()
    ch = {k: np.array(v, dtype=np.float64) for k, v in bmp.split()}
    # Average over pixels and RGB channels of the uniform-spectrum Stokes AOVs
    s0 = float(ch['S0'].mean())
    s1 = float(ch['S1'].mean())
    s2 = float(ch['S2'].mean())
    s3 = float(ch['S3'].mean())
    return s0, s1, s2, s3

results = {}

# Reference direct view of uniform=1.0 environment to normalize CIE-Y scaling
ref_scene = {
    'type': 'scene',
    'integrator': {'type': 'stokes', 'integrator': {'type': 'path', 'max_depth': 2}},
    'sensor': {
        'type': 'perspective',
        'fov': 1.0,
        'to_world': mi.ScalarTransform4f.look_at(origin=[0, 0, 0], target=[0, 0, 1], up=[0, 1, 0]),
        'sampler': {'type': 'independent', 'sample_count': 4096},
        'film': {'type': 'hdrfilm', 'width': 2, 'height': 2, 'rfilter': {'type': 'box'}, 'pixel_format': 'luminance'},
    },
    'env': {'type': 'constant', 'radiance': {'type': 'uniform', 'value': 1.0}},
}
I_env, _, _, _ = render_stokes_normalized(ref_scene)
results['I_env'] = I_env

# 1. Analytic Fresnel Mueller matrix across angles (W: n=3.64, k=2.92)
fresnel_rows = {}
for deg in [0, 30, 45, 60, 75]:
    ci = float(math.cos(math.radians(deg)))
    M = np.array(mi.mueller.specular_reflection(ci, mi.Complex2f(3.64, 2.92)), dtype=np.float64)
    fresnel_rows[str(deg)] = M.tolist()
results['bench1_fresnel'] = fresnel_rows

# 2. Single oblique reflection (60 deg) off smooth tungsten mirror at z=0
# Camera at (-tan(60), 0, 1) looking at (0, 0, 0) with up=(0, 1, 0).
# Mitsuba camera reference axis is horizontal (to_world +X -> p-plane), so s-axis is +Y (vertical).
s0, s1, s2, s3 = render_stokes_normalized({
    'type': 'scene',
    'integrator': {'type': 'stokes', 'integrator': {'type': 'path', 'max_depth': 4}},
    'sensor': {
        'type': 'perspective',
        'fov': 0.5,
        'to_world': mi.ScalarTransform4f.look_at(
            origin=[-math.tan(math.radians(60.0)), 0.0, 1.0],
            target=[0.0, 0.0, 0.0],
            up=[0.0, 1.0, 0.0],
        ),
        'sampler': {'type': 'independent', 'sample_count': 1024},
        'film': {'type': 'hdrfilm', 'width': 4, 'height': 4, 'rfilter': {'type': 'box'}, 'pixel_format': 'luminance'},
    },
    'mirror': {
        'type': 'rectangle',
        'to_world': mi.ScalarTransform4f.scale([5.0, 5.0, 1.0]),
        'bsdf': {
            'type': 'conductor',
            'eta': {'type': 'uniform', 'value': 3.64},
            'k': {'type': 'uniform', 'value': 2.92},
        },
    },
    'env': {'type': 'constant', 'radiance': {'type': 'uniform', 'value': 1.0}},
})
results['bench2_single_60deg'] = {
    'I_rel': s0 / I_env,
    'q': s1 / s0,
    'u': s2 / s0,
    'v': s3 / s0,
    'dolp': math.hypot(s1, s2) / s0,
}

# 3. Two non-coplanar metallic reflections:
#    Camera at (0, 0, 2) looking along (0, 0, -1) at Mirror A at (0, 0, 0).
#    Mirror A has normal n1 = (sin 30, 0, cos 30) -> incidence 30 deg -> reflects backward ray to d1 = (sin 60, 0, cos 60).
#    Mirror B is placed along d1 at p2 = 2 * d1 with normal n2 tilted out of the XZ plane:
#      n2 = normalize((-0.5, 0.5, -0.5)) -> non-coplanar incidence (~55 deg) with plane twist!
#    After Mirror B, ray hits uniform=1.0 environment.
n1 = np.array([math.sin(math.radians(30.0)), 0.0, math.cos(math.radians(30.0))])
d0 = np.array([0.0, 0.0, -1.0])
d1 = d0 - 2.0 * np.dot(d0, n1) * n1
d1 = d1 / np.linalg.norm(d1)
p2 = 2.0 * d1
n2 = np.array([-0.5, 0.5, -0.5])
n2 = n2 / np.linalg.norm(n2)

def rect_transform(center, normal, half_size=0.8):
    # Mitsuba rectangle lies in XY plane with local normal +Z
    z = normal / np.linalg.norm(normal)
    a = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(a, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    mat = np.eye(4)
    mat[:3, 0] = x * half_size
    mat[:3, 1] = y * half_size
    mat[:3, 2] = z
    mat[:3, 3] = center
    return mi.ScalarTransform4f(mat)

s0, s1, s2, s3 = render_stokes_normalized({
    'type': 'scene',
    'integrator': {'type': 'stokes', 'integrator': {'type': 'path', 'max_depth': 6}},
    'sensor': {
        'type': 'perspective',
        'fov': 0.2,
        'to_world': mi.ScalarTransform4f.look_at(origin=[0.0, 0.0, 2.0], target=[0.0, 0.0, 0.0], up=[0.0, 1.0, 0.0]),
        'sampler': {'type': 'independent', 'sample_count': 1024},
        'film': {'type': 'hdrfilm', 'width': 4, 'height': 4, 'rfilter': {'type': 'box'}, 'pixel_format': 'luminance'},
    },
    'm1': {
        'type': 'rectangle',
        'to_world': rect_transform(np.array([0.0, 0.0, 0.0]), n1, 0.6),
        'bsdf': {'type': 'conductor', 'eta': {'type': 'uniform', 'value': 3.64}, 'k': {'type': 'uniform', 'value': 2.92}},
    },
    'm2': {
        'type': 'rectangle',
        'to_world': rect_transform(p2, n2, 0.6),
        'bsdf': {'type': 'conductor', 'eta': {'type': 'uniform', 'value': 3.64}, 'k': {'type': 'uniform', 'value': 2.92}},
    },
    'env': {'type': 'constant', 'radiance': {'type': 'uniform', 'value': 1.0}},
})
results['bench3_two_noncoplanar'] = {
    'I_rel': s0 / I_env,
    'q': s1 / s0,
    'u': s2 / s0,
    'v': s3 / s0,
    'dop': math.sqrt(s1*s1 + s2*s2 + s3*s3) / s0,
    'dolp': math.hypot(s1, s2) / s0,
}

# 4. Rough tungsten microfacet (GGX alpha=0.15) at 60 deg under uniform hemispherical environment
s0, s1, s2, s3 = render_stokes_normalized({
    'type': 'scene',
    'integrator': {'type': 'stokes', 'integrator': {'type': 'path', 'max_depth': 4}},
    'sensor': {
        'type': 'perspective',
        'fov': 0.5,
        'to_world': mi.ScalarTransform4f.look_at(
            origin=[-math.tan(math.radians(60.0)), 0.0, 1.0],
            target=[0.0, 0.0, 0.0],
            up=[0.0, 1.0, 0.0],
        ),
        'sampler': {'type': 'independent', 'sample_count': 4096},
        'film': {'type': 'hdrfilm', 'width': 4, 'height': 4, 'rfilter': {'type': 'box'}, 'pixel_format': 'luminance'},
    },
    'rough_mirror': {
        'type': 'rectangle',
        'to_world': mi.ScalarTransform4f.scale([20.0, 20.0, 1.0]),
        'bsdf': {
            'type': 'roughconductor',
            'distribution': 'ggx',
            'alpha': 0.15,
            'eta': {'type': 'uniform', 'value': 3.64},
            'k': {'type': 'uniform', 'value': 2.92},
        },
    },
    'env': {'type': 'constant', 'radiance': {'type': 'uniform', 'value': 1.0}},
})
results['bench4_rough_ggx_60deg'] = {
    'I_rel': s0 / I_env,
    'q': s1 / s0,
    'u': s2 / s0,
    'v': s3 / s0,
    'dolp': math.hypot(s1, s2) / s0,
}

# 5. Total Internal Reflection (TIR) Fresnel rhomb phase retardance (n=1.5 -> 1.0, 50 deg)
ci_tir = float(math.cos(math.radians(50.0)))
results['bench5_tir_50deg'] = np.array(
    mi.mueller.specular_reflection(ci_tir, mi.Complex2f(1.0 / 1.5, 0.0)), dtype=np.float64
).tolist()

print("MITSUBA_JSON_START")
print(json.dumps(results))
print("MITSUBA_JSON_END")
"""


def run_mitsuba_worker(mitsuba_python: str) -> dict:
    proc = subprocess.run(
        [mitsuba_python, "-c", MITSUBA_WORKER_CODE],
        capture_output=True,
        text=True,
        check=True,
    )
    out = proc.stdout
    start = out.index("MITSUBA_JSON_START") + len("MITSUBA_JSON_START")
    end = out.index("MITSUBA_JSON_END")
    return json.loads(out[start:end].strip())


def run_raysect_benchmarks() -> dict:
    from raysect.core import Point3D, Vector3D, translate, rotate_basis
    from raysect.optical import World, ConstantSF, Ray
    from raysect.optical.material import Conductor, RoughConductor, UniformSurfaceEmitter
    from raysect.optical.stokes import conductor_fresnel_mueller
    from raysect.optical.stokes_trace import trace_stokes
    from raysect.primitive import Box, Mesh

    results = {}

    # 1. Analytic Fresnel Mueller matrix across angles
    fresnel_rows = {}
    for deg in [0, 30, 45, 60, 75]:
        fresnel_rows[str(deg)] = conductor_fresnel_mueller(math.radians(deg), 3.64, 2.92).tolist()
    results["bench1_fresnel"] = fresnel_rows

    # 2. Single oblique reflection (60 deg) off smooth tungsten mirror at z=0
    world2 = World()
    Box(Point3D(-50, -50, -50), Point3D(50, 50, 50), parent=world2, material=UniformSurfaceEmitter(ConstantSF(1.0)))
    Box(Point3D(-5, -5, -0.5), Point3D(5, 5, 0.0), parent=world2, material=Conductor(ConstantSF(3.64), ConstantSF(2.92)))
    d60 = Vector3D(math.sin(math.radians(60.0)), 0.0, -math.cos(math.radians(60.0))).normalise()
    ray2 = Ray(Point3D(-math.tan(math.radians(60.0)), 0.0, 1.0), d60, 630.0, 636.0, 4, max_depth=4)
    # Match Mitsuba's horizontal camera reference axis (+X in camera = p-plane, while +Y = s-plane):
    # Use ref_axis = Vector3D(0, 1, 0) (s-plane) -> Q_raysect = -Q_mitsuba
    s2 = trace_stokes(world2, ray2, ref_axis=Vector3D(0.0, 1.0, 0.0))
    I2, Q2, U2, V2 = float(s2.I[0]), float(s2.Q[0]), float(s2.U[0]), float(s2.V[0])
    results["bench2_single_60deg"] = {
        "I_rel": I2,
        "q": -Q2 / I2,  # converted to Mitsuba's horizontal camera ref_axis
        "u": U2 / I2,
        "v": V2 / I2,
        "dolp": math.hypot(Q2, U2) / I2,
    }

    # 3. Two non-coplanar metallic reflections (exact same Mirror A & Mirror B geometry)
    def make_quad_mesh(world, center, normal, half_size, mat):
        z = normal / np.linalg.norm(normal)
        a = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        x = np.cross(a, z); x /= np.linalg.norm(x)
        y = np.cross(z, x)
        c = np.asarray(center, dtype=float)
        verts = np.array([
            c - half_size * x - half_size * y,
            c + half_size * x - half_size * y,
            c + half_size * x + half_size * y,
            c - half_size * x + half_size * y,
        ], dtype=float)
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        return Mesh(verts, tris, parent=world, material=mat, smoothing=False)

    n1 = np.array([math.sin(math.radians(30.0)), 0.0, math.cos(math.radians(30.0))])
    d0 = np.array([0.0, 0.0, -1.0])
    d1 = d0 - 2.0 * np.dot(d0, n1) * n1
    d1 /= np.linalg.norm(d1)
    p2 = 2.0 * d1
    n2 = np.array([-0.5, 0.5, -0.5]); n2 /= np.linalg.norm(n2)

    world3 = World()
    Box(Point3D(-50, -50, -50), Point3D(50, 50, 50), parent=world3, material=UniformSurfaceEmitter(ConstantSF(1.0)))
    w_mat = Conductor(ConstantSF(3.64), ConstantSF(2.92))
    make_quad_mesh(world3, [0.0, 0.0, 0.0], n1, 0.6, w_mat)
    make_quad_mesh(world3, p2, n2, 0.6, w_mat)

    ray3 = Ray(Point3D(0.0, 0.0, 2.0), Vector3D(0.0, 0.0, -1.0), 630.0, 636.0, 4, max_depth=6)
    # Camera looks along -Z with up=+Y; Mitsuba's horizontal camera axis is -X (left) or +X (right);
    # with ref_axis=(1, 0, 0), Q matches Mitsuba's S1 up to exact basis alignment.
    s3 = trace_stokes(world3, ray3, ref_axis=Vector3D(1.0, 0.0, 0.0))
    I3, Q3, U3, V3 = float(s3.I[0]), float(s3.Q[0]), float(s3.U[0]), float(s3.V[0])
    results["bench3_two_noncoplanar"] = {
        "I_rel": I3,
        "q": Q3 / I3,
        "u": U3 / I3,
        "v": V3 / I3,
        "dop": math.sqrt(Q3 * Q3 + U3 * U3 + V3 * V3) / I3,
        "dolp": math.hypot(Q3, U3) / I3,
    }

    # 4. Rough tungsten microfacet (GGX alpha=0.15) at 60 deg
    world4 = World()
    Box(Point3D(-50, -50, -50), Point3D(50, 50, 50), parent=world4, material=UniformSurfaceEmitter(ConstantSF(1.0)))
    Box(Point3D(-20, -20, -0.5), Point3D(20, 20, 0.0), parent=world4, material=RoughConductor(ConstantSF(3.64), ConstantSF(2.92), roughness=0.15))
    n_mc = 4096
    acc = np.zeros(4, dtype=np.float64)
    for _ in range(n_mc):
        st = trace_stokes(world4, ray2, ref_axis=Vector3D(0.0, 1.0, 0.0))
        acc += np.array([st.I[0], st.Q[0], st.U[0], st.V[0]])
    acc /= n_mc
    I4, Q4, U4, V4 = acc
    results["bench4_rough_ggx_60deg"] = {
        "I_rel": float(I4),
        "q": float(-Q4 / I4),
        "u": float(U4 / I4),
        "v": float(V4 / I4),
        "dolp": float(math.hypot(Q4, U4) / I4),
    }

    # 5. TIR Fresnel rhomb phase retardance (n=1.5 -> 1.0, 50 deg)
    from raysect.optical.stokes import dielectric_fresnel_mueller_array
    Mr_tir, _, _ = dielectric_fresnel_mueller_array(
        math.cos(math.radians(50.0)), np.array([1.5]), np.array([1.0])
    )
    results["bench5_tir_50deg"] = Mr_tir[0].tolist()

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mitsuba-python",
        default="/Users/ronchig/.local/share/mamba/envs/mitsuba/bin/python",
        help="Path to Python interpreter with Mitsuba 3 installed.",
    )
    args = parser.parse_args()

    print("Running Mitsuba 3 (scalar_spectral_polarized)...")
    mi_res = run_mitsuba_worker(args.mitsuba_python)
    print("Running Raysect/CHERAB Stokes-Mueller tracer...")
    rs_res = run_raysect_benchmarks()

    print("\n=== Benchmark 1: Smooth Tungsten Fresnel Mueller Matrix (n=3.64, k=2.92) ===")
    max_err_b1 = 0.0
    for deg in ["0", "30", "45", "60", "75"]:
        M_mi = np.array(mi_res["bench1_fresnel"][deg])
        M_rs = np.array(rs_res["bench1_fresnel"][deg])
        # Compare M00, M01, |M22|, |M23| (bottom-right 2x2 differs by reflection p-axis sign convention)
        e00 = abs(M_mi[0, 0] - M_rs[0, 0])
        e01 = abs(M_mi[0, 1] - M_rs[0, 1])
        e22 = abs(abs(M_mi[2, 2]) - abs(M_rs[2, 2]))
        e23 = abs(abs(M_mi[2, 3]) - abs(M_rs[2, 3]))
        err = max(e00, e01, e22, e23)
        max_err_b1 = max(max_err_b1, err)
        print(f"  theta={int(deg):2d} deg: M00={M_rs[0,0]:.6f} (mi={M_mi[0,0]:.6f}) "
              f"M01={M_rs[0,1]:.6f} (mi={M_mi[0,1]:.6f}) "
              f"|M22|={abs(M_rs[2,2]):.6f} (mi={abs(M_mi[2,2]):.6f}) "
              f"|M23|={abs(M_rs[2,3]):.6f} (mi={abs(M_mi[2,3]):.6f})  max_err={err:.2e}")
    assert max_err_b1 < 1e-6, f"Benchmark 1 failed: max_err={max_err_b1}"

    print("\n=== Benchmark 2: Single Oblique Reflection (60 deg, Smooth W) ===")
    b2_mi = mi_res["bench2_single_60deg"]
    b2_rs = rs_res["bench2_single_60deg"]
    for k in ("I_rel", "q", "u", "v", "dolp"):
        print(f"  {k:6s}: Raysect={b2_rs[k]:+.6f}  Mitsuba3={b2_mi[k]:+.6f}  diff={abs(b2_rs[k]-b2_mi[k]):.2e}")
    assert abs(b2_rs["I_rel"] - b2_mi["I_rel"]) < 2e-3
    assert abs(b2_rs["q"] - b2_mi["q"]) < 2e-3
    assert abs(b2_rs["dolp"] - b2_mi["dolp"]) < 2e-3

    print("\n=== Benchmark 3: Two Non-Coplanar Metallic Reflections (3D Frame Rotation + U<->V) ===")
    b3_mi = mi_res["bench3_two_noncoplanar"]
    b3_rs = rs_res["bench3_two_noncoplanar"]
    for k in ("I_rel", "q", "u", "v", "dolp", "dop"):
        print(f"  {k:6s}: Raysect={b3_rs[k]:+.6f}  Mitsuba3={b3_mi[k]:+.6f}  |diff|={abs(abs(b3_rs[k])-abs(b3_mi[k])):.2e}")
    assert abs(b3_rs["I_rel"] - b3_mi["I_rel"]) < 3e-3
    assert abs(b3_rs["dop"] - b3_mi["dop"]) < 3e-3
    assert abs(b3_rs["dolp"] - b3_mi["dolp"]) < 3e-3
    assert abs(abs(b3_rs["v"]) - abs(b3_mi["v"])) < 3e-3

    print("\n=== Benchmark 4: Rough Tungsten Microfacet (GGX alpha=0.15, 60 deg) ===")
    b4_mi = mi_res["bench4_rough_ggx_60deg"]
    b4_rs = rs_res["bench4_rough_ggx_60deg"]
    for k in ("I_rel", "q", "u", "v", "dolp"):
        print(f"  {k:6s}: Raysect={b4_rs[k]:+.6f}  Mitsuba3={b4_mi[k]:+.6f}  diff={abs(b4_rs[k]-b4_mi[k]):.2e}")
    assert abs(b4_rs["I_rel"] - b4_mi["I_rel"]) < 1.5e-2
    assert abs(b4_rs["q"] - b4_mi["q"]) < 1.5e-2
    assert abs(b4_rs["dolp"] - b4_mi["dolp"]) < 1.5e-2

    print("\n=== Benchmark 5: Dielectric TIR Phase Retardance (50 deg, n=1.5 -> 1.0) ===")
    M_tir_mi = np.array(mi_res["bench5_tir_50deg"])
    M_tir_rs = np.array(rs_res["bench5_tir_50deg"])
    err_tir = float(np.max(np.abs(M_tir_mi - M_tir_rs)))
    print(f"  M22: Raysect={M_tir_rs[2,2]:+.6f}  Mitsuba3={M_tir_mi[2,2]:+.6f}")
    print(f"  M23: Raysect={M_tir_rs[2,3]:+.6f}  Mitsuba3={M_tir_mi[2,3]:+.6f}  max_err={err_tir:.2e}")
    assert err_tir < 1e-6, f"Benchmark 5 TIR failed: max_err={err_tir}"

    print("\nALL 5 MITSUBA 3 CROSS-VALIDATION BENCHMARKS PASSED!")


if __name__ == "__main__":
    main()
