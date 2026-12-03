# Polarized Stokes–Mueller Radiative Transport in CHERAB Core

This document describes how to use the polarized **Stokes–Mueller plasma & beam emission models**, **native Apple Metal / NVIDIA CUDA GPU Stokes ray-tracing kernels**, and **polarimetric synthetic-diagnostic tools** implemented on the `feature/polarized-stokes-transport` branch of **CHERAB Core**.

> **Installation note (existing environments):** Running `pip install` into an active Python/conda environment overwrites the existing installation in that environment. To keep an existing installation untouched, install into a fresh environment (e.g., `mamba create -n cherab-stokes python=3.11 && mamba activate cherab-stokes`). To overwrite an existing `raysect` / `cherab` / `cherab-solps` installation cleanly when version numbers are unchanged (avoiding `Requirement already satisfied` on dependencies), run:
> ```bash
> pip install --upgrade --force-reinstall --no-deps \
>   "git+https://github.com/gronchi/raysect.git@feature/polarized-stokes-transport" \
>   "git+https://github.com/gronchi/cherab-core.git@feature/polarized-stokes-transport" \
>   "git+https://github.com/gronchi/cherab-solps.git@feature/polarized-stokes-transport"
> ```

---

## 1. Overview of New Physics & Capabilities

1. **Polarized Magnetized Plasma Emission (Zeeman Effect)**
   - `ZeemanTriplet` (`cherab.core.model.lineshape.zeeman`) computes full spectral Stokes $[I, Q, U, V](\lambda)$ emission for the $\pi$ ($\Delta m = 0$) and $\sigma^\pm$ ($\Delta m = \pm 1$) components in the local magnetic field frame $\hat{\mathbf{b}}$, automatically rotated into the ray's Stokes reference frame.
   - Supported natively by `ExcitationLine`, `RecombinationLine`, `ThermalCXLine`, and `PlasmaMaterial.integrate_stokes`.
   - Uses the exact backward-observation Doppler shift convention ($\hat{\mathbf{d}}_{\mathrm{obs}} = -\hat{\mathbf{k}}_{\mathrm{fwd}}$), matching scalar CHERAB transport identically.
   - Unpolarized plasma models (e.g., `Bremsstrahlung`, `GaussianLine`) emit $[I(\lambda), 0, 0, 0]^T$ and subsequently acquire polarization upon metallic/dielectric wall reflections.

2. **Polarized Motional Stark Effect (MSE) Beam Emission**
   - `BeamEmissionMultiplet` and `BeamEmissionLine` (`cherab.core.model.beam.emission`) emit all 9 Stark multiplet components ($\pi$ linearly polarized $\parallel \mathbf{E}_\perp$, $\sigma$ linearly polarized $\perp \mathbf{E}_\perp$ where $\mathbf{E} = \mathbf{v}_{\mathrm{beam}} \times \mathbf{B}$) through `BeamMaterial.integrate_stokes`.

3. **Native GPU Stokes–Mueller Transport (Apple Metal & NVIDIA CUDA)**
   - `GPUEngine` (`MetalEngine` on macOS, `CUDAEngine` on Linux) implements `observe_stokes(...)` for `SightLine`, `FibreOptic`, and `PinholeCamera`.
   - Uses a per-path `StokesBounce` chain (`MAX_STOKES_BOUNCES = 16`) with 32-knot spectral interpolation (`sample_nk_knot`) so **exact wavelength dispersion** of optical constants $(n(\lambda), k(\lambda))$, thin-film Airy interference, diffuse albedo, and surface emission is preserved at every spectral bin.
   - Supports all 10 compiled material types (`AbsorbingSurface`, `Lambert`, `Conductor`, `RoughConductor`, `UniformSurfaceEmitter`, `Dielectric`, `AnisotropicRoughConductor`, `PolarisedMixture`, `ThinFilmConductor`, `MeasuredMuellerBRDF`).
   - **Zero overhead on scalar ray tracing**: existing scalar GPU shaders (`plasma_trace.metal`, `spectral_trace.metal`, `optical_trace.metal`) are untouched.

4. **Polarimetry & Wall Calibration Toolkit (`cherab.tools.polarimetry`)**
   - `compute_mueller_transfer_operator` & `apply_mueller_transfer_operator`: precomputes linear emissivity-to-Stokes transfer operators $\mathbf{G}_{d,v,a}(\lambda)$.
   - `run_surface_prior_ensemble`: propagates correlated wall-surface prior draws through polarized and scalar transport to quantify reflected fraction $f_{\mathrm{refl}}(\lambda)$ and polarization-neglect bias $\delta_{\mathrm{pol}}(\lambda)$.
   - `fit_wall_surface_parameters` & `fit_conductor_nk_from_mueller`: recovers wall optical constants $(n, k)$ and mixture parameters from polarimetric observations.

---

## 2. Polarized Plasma & Beam Emission

### Magnetized Zeeman Plasma Sightline (CPU or GPU)

```python
import numpy as np
from raysect.core import Point3D, Vector3D, translate
from raysect.optical import World, ConstantSF
from raysect.optical.library.metal import Tungsten
from raysect.optical.material.polarised import ThinFilmConductor, LinearPolariser
from raysect.optical.observer import FibreOptic, StokesSpectralPipeline0D, observe_stokes
from raysect.primitive import Cylinder

from cherab.core import Plasma, Species, Line, Maxwellian, deuterium
from cherab.core.math import Constant3D, ConstantVector3D
from cherab.core.model import ExcitationLine
from cherab.core.model.lineshape import ZeemanTriplet
from cherab.core.gpu import GPUEngine, is_gpu_available

world = World()

# 1. Build plasma with B-field and ZeemanTriplet lineshape
plasma = Plasma(parent=world)
plasma.geometry = Cylinder(radius=1.0, height=2.0, transform=translate(0, 0, -1.0))
plasma.b_field = ConstantVector3D(Vector3D(0, 12.0, 0))  # 12 T toroidal field
plasma.electron_distribution = Maxwellian(1e20, 50.0, Vector3D(0, 0, 0), 9.109e-31)
# ... attach atomic_data and ion/neutral species ...

d_alpha = Line(deuterium, 0, (3, 2))
plasma.models = [ExcitationLine(d_alpha, lineshape=ZeemanTriplet)]

# 2. First wall (e.g., oxidized tungsten tile)
w = Tungsten()
wall_mat = ThinFilmConductor(
    index=w.index,
    extinction=w.extinction,
    film_index=ConstantSF(2.3),
    thickness_nm=30.0,
    roughness=0.15,
)
# ... assign wall_mat to wall mesh/primitives in world ...

# 3. Polarized FibreOptic observer (with optional diagnostic analyser)
analyser = LinearPolariser(angle=0.0).mueller_matrix()
pipe = StokesSpectralPipeline0D(ref_axis=Vector3D(0, 1, 0), detector_mueller=analyser)

fibre = FibreOptic(
    pipelines=[pipe],
    acceptance_angle=5.0,
    radius=0.002,
    min_wavelength=655.6,
    max_wavelength=656.6,
    spectral_bins=200,
    pixel_samples=256,
    ray_max_depth=4,
    parent=world,
)

# Attach GPUEngine for automatic Metal/CUDA acceleration (falls back to CPU if unavailable)
if is_gpu_available():
    fibre.render_engine = GPUEngine()

# Observe (set record_bounces=True on CPU to separate direct vs. reflected bounces)
res = observe_stokes(fibre, use_gpu=True)
print("Stokes [I, Q, U, V] shape:", res.mean.shape)  # (4, 200)
```

### Motional Stark Effect (MSE) Neutral Beam

Attach `BeamEmissionLine` (using `BeamEmissionMultiplet`) to a `cherab.core.Beam` as usual; calling `observe_stokes` on any observer viewing the beam automatically integrates the polarized 9-component Stark multiplet through `BeamMaterial.integrate_stokes` and transports it across all vessel wall reflections and diagnostic optics.

---

## 3. Direct GPU Stokes Invocation

`observe_stokes(observer, use_gpu=True)` automatically calls `observer.render_engine.observe_stokes(...)` when `record_bounces=False`. You can also call the GPU engine directly:

```python
from cherab.core.gpu import GPUEngine, gpu_device_info

print(gpu_device_info())
engine = GPUEngine(fallback=True)

# 0D (SightLine / FibreOptic) or 2D (PinholeCamera)
res = engine.observe_stokes(
    observer,
    ref_axis=Vector3D(1, 0, 0),
    detector_mueller=analyser,
    samples=512,
    max_depth=5,
)
```

> **Note**: When `record_bounces=True` is requested (for per-bounce decomposition and `f_refl()`), `observe_stokes` automatically uses the CPU bounce-recording path.

---

## 4. Polarimetry Tools (`cherab.tools.polarimetry`)

### Linear Mueller Transfer Operator $\mathbf{G}_{d,v,a}(\lambda)$

Precompute the linear operator mapping voxel-resolved direction-independent transition emissivities $\varepsilon_{v,a}(\lambda)$ (for $a \in \{\pi, \sigma^-, \sigma^+\}$) to detector Stokes spectra $\mathbf{S}_d(\lambda)$ across all direct, metallic, and dielectric wall paths:

```python
from cherab.tools.polarimetry import (
    compute_mueller_transfer_operator,
    apply_mueller_transfer_operator,
)

G = compute_mueller_transfer_operator(
    world=world,
    rays=detector_rays,           # sequence of Ray (one per detector chord)
    voxel_locator=locate_voxel,   # Point3D -> int voxel index in [0, n_voxels) or -1
    n_voxels=n_voxels,
    b_field_fn=plasma.b_field,    # Point3D -> Vector3D
    ref_axes=detector_ref_axes,   # optional per-detector reference axes
    detector_muellers=det_M_list, # optional per-detector (4, 4) Mueller matrices
    step=0.01,
    samples_per_ray=64,
    max_depth=4,
)
# G has shape (n_det, n_voxels, 3, 4, bins)

# Fast forward evaluation for any emissivity array of shape (n_voxels, 3, bins):
stokes_det = apply_mueller_transfer_operator(G, emissivities)  # shape (n_det, 4, bins)
```

### Surface-State Prior Ensemble Propagation

Quantify the uncertainty in reflected fraction $f_{\mathrm{refl}}(\lambda)$ and polarization-neglect error $\delta_{\mathrm{pol}}(\lambda) = (I_{\mathrm{Stokes}} - I_{\mathrm{scalar}}) / I_{\mathrm{scalar}}$ across an ensemble of wall-surface states:

```python
from cherab.tools.polarimetry import run_surface_prior_ensemble

def build_scene(params):
    # Construct (world, observer_0d) using params["roughness"], params["thickness_nm"], etc.
    ...
    return world, fibre

summary = run_surface_prior_ensemble(
    build_scene_fn=build_scene,
    prior_draws=prior_param_dicts,
    samples=64,
    max_depth=4,
    ref_axis=Vector3D(1, 0, 0),
)

print("Median f_refl:", summary.f_refl_median)
print("90% CI f_refl:", summary.f_refl_ci90)
print("Median delta_pol:", summary.delta_pol_median)
print("90% CI delta_pol:", summary.delta_pol_ci90)
```

### Polarimetric Wall Calibration

Recover wall optical constants $(n, k)$—and optionally specular/diffuse mixture parameters $(f_{\mathrm{spec}}, \rho_{\mathrm{diff}})$—from angle-resolved active polarimetry measurements:

```python
from cherab.tools.polarimetry import fit_conductor_nk_from_mueller, fit_wall_surface_parameters

cal = fit_conductor_nk_from_mueller(
    angles_rad=theta_grid,         # incidence angles in radians
    input_stokes=probe_states,     # shape (n_states, 4)
    measured_stokes=meas_stokes,   # shape (n_angles, n_states, 4)
    p0=(3.5, 3.0, 0.8, 0.1),
    fit_mixture=True,
    sigma=meas_sigma,
)
print("Fitted parameters:", cal.as_dict())
print("1-sigma uncertainties:", cal.uncertainties_dict())
print("Reduced chi^2:", cal.chi2_red)
```

---

## 5. Verification & Cross-Validation Tests

Run the full 25-test Stokes–Mueller V&V suite (covering CPU, Metal GPU parity across all 10 materials, Doppler sign, spectral dispersion, dielectric transfer operators, `FibreOptic` $\cos\theta$ weighting, Cloude PSD validation, and depth-limit emission):

```bash
cd /tmp && MPLBACKEND=Agg pytest -v /path/to/cherab-core/cherab/core/model/tests/test_stokes_transport.py
```

Run the 5-test Mitsuba 3.7.1 (`scalar_spectral_polarized`) cross-validation suite (requires `mitsuba` installed in the active Python environment):

```bash
cd /tmp && python /path/to/cherab-core/cherab/core/model/tests/cross_validate_mitsuba3.py
```
