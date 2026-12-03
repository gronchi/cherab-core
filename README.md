[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.1206141.svg)](https://doi.org/10.5281/zenodo.1206141)
[![Build Status](https://github.com/cherab/core/actions/workflows/ci.yml/badge.svg)](https://github.com/cherab/core/actions/workflows/ci.yml/badge.svg)

Cherab
======

Welcome to the Cherab project.

Please see our [documentation](https://cherab.github.io/documentation/index.html)
for guidance on using the code.

Installation
------------

Cherab is a modular framework consisting of a core package (`cherab-core`) and
optional feature packages (e.g. `cherab-solps`, `cherab-openadas`). Both
**Linux** and **macOS** (including Apple Silicon) are supported on Python >= 3.9
with NumPy >= 2.0 and Cython ~= 3.1.

### Installing This Branch

This `feature/polarized-stokes-transport` branch includes CPU ray-tracing
optimizations as well as optional GPU ray-tracing backends (Apple Metal on macOS
and NVIDIA CUDA on Linux) and depends on the matching `raysect` fork branch:

```bash
pip install "git+https://github.com/gronchi/cherab-core.git@feature/polarized-stokes-transport"
```

*(Upstream stable releases without these branch features remain available via
`pip install cherab` or `conda install -c conda-forge cherab`.)*

### Building from Source (Developers)

Clone the repository inside a virtual or conda environment, install the build
dependencies (including the matching `raysect` branch), and build locally:

```bash
git clone -b feature/polarized-stokes-transport https://github.com/gronchi/cherab-core.git
cd cherab-core
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .
```

After modifying Cython (`.pyx`/`.pxd`), Metal (`.mm`), or CUDA (`.cu`/`.cuh`)
sources, rebuild with:

```bash
pip install --no-build-isolation --no-deps -e .
```

Compilation runs in parallel using all available CPU cores by default; override
this with `CHERAB_NCPU=<N>`.

As all Cherab add-on packages depend on `cherab-core`, install `cherab-core`
before building namespace submodules such as `cherab-solps`.

### GPU Acceleration (Apple Metal & NVIDIA CUDA)

`setup.py` automatically builds the native GPU backend when the platform
toolchain is present:

- **macOS (Apple Silicon / Metal)**: automatically compiles
  `cherab.core.gpu._metal_backend` using the system Metal framework.
- **Linux (NVIDIA CUDA)**: automatically detects `nvcc` (via `CUDA_HOME`,
  `CUDA_PATH`, `CUDA_ROOT`, `PATH`, or `/usr/local/cuda`) and compiles
  `cherab.core.gpu._cuda_backend`.
  - Override target GPU architectures with e.g. `CHERAB_CUDA_ARCH=80,86,89`.
  - Disable CUDA compilation with `CHERAB_DISABLE_CUDA=1`.

Use `GPUEngine` in observers to automatically select the available GPU backend
(with transparent CPU fallback via `MulticoreEngine` for unsupported scenes):

```python
from cherab.core.gpu import GPUEngine, is_gpu_available

if is_gpu_available():
    camera.render_engine = GPUEngine()
```

Governance
----------

The management of the project is divided into Scientific and Technical Project
Management. The Scientific management happens through the normal community
routes such as JET and MST1 task force meetings, ITPA meetings, etc.

The Technical Management Committee (TMC) is a smaller subset of the community,
being responsible for ensuring the integrity and high code quality of Cherab is
maintained. These TMC members would have in-depth knowledge of the code base
through a demonstrated history of contributing to the project. The TMC would
primarily be responsible for accepting / rejecting merge requests on the basis
of code / physics algorithm quality standards.


TMC Members
-----------

- Jack Lovell (Oak Ridge National Laboratory, USA)
- Matej Tomes (Institute of Plasma Physics of the Czech Academy of Sciences, Czechia)
- Koyo Munechika (ITER Organisation)
- Jakub Svoboda (Institute of Plasma Physics of the Czech Academy of Sciences, Czechia)


Former TMC Members
-----------

- Alys Brett (chairwoman, master account holder, responsible for delegation, UKAEA, UK)
- Matt Carr (External consultant, diagnostic physics models)
- Alex Meakins (External consultant, Architecture, software integrity)
- Vlad Neverov (NRC Kurchatov Institute, Moscow)


Citing The Code
---------------
* Dr Carine Giroud, Dr Alex Meakins, Dr Matthew Carr, Dr Alfonso Baciero, &
Mr Corentin Bertrand. (2018, March 23). Cherab Spectroscopy Modelling Framework
(Version v0.1.0). Zenodo. http://doi.org/10.5281/zenodo.1206142
