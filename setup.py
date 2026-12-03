from collections import defaultdict
import sys
import os
import os.path as path
from pathlib import Path
import multiprocessing
import re
import shutil
import subprocess
import numpy
from setuptools import setup, find_namespace_packages, Extension
from setuptools.command.build_ext import build_ext as _build_ext
from Cython.Build import cythonize


def _find_cuda_toolkit():
    """Detect NVIDIA CUDA toolkit (nvcc, include dir, lib dir, version) on Linux."""
    if not sys.platform.startswith("linux") or os.environ.get("CHERAB_DISABLE_CUDA") == "1":
        return None

    nvcc_candidates = []
    for env_var in ("CUDA_HOME", "CUDA_PATH", "CUDA_ROOT"):
        root = os.environ.get(env_var)
        if root:
            nvcc_candidates.append(path.join(root, "bin", "nvcc"))
    which_nvcc = shutil.which("nvcc")
    if which_nvcc:
        nvcc_candidates.append(which_nvcc)
    nvcc_candidates.append("/usr/local/cuda/bin/nvcc")

    nvcc_path = None
    for cand in nvcc_candidates:
        if cand and path.isfile(cand) and os.access(cand, os.X_OK):
            nvcc_path = path.realpath(cand)
            break
    if not nvcc_path:
        return None

    cuda_root = path.dirname(path.dirname(nvcc_path))
    include_dir = path.join(cuda_root, "include")
    if not path.isdir(include_dir) and path.isdir(path.join(cuda_root, "..", "cuda", "include")):
        include_dir = path.normpath(path.join(cuda_root, "..", "cuda", "include"))
    lib_dir = None
    for rel in ("lib64", "targets/x86_64-linux/lib", "lib", "../cuda/lib64", "../cuda/targets/x86_64-linux/lib"):
        cand_lib = path.normpath(path.join(cuda_root, rel))
        if path.isdir(cand_lib) and (
            path.exists(path.join(cand_lib, "libcudart.so"))
            or path.exists(path.join(cand_lib, "libcudart_static.a"))
        ):
            lib_dir = cand_lib
            break
    if not lib_dir:
        return None

    # Parse CUDA release major.minor (e.g. "release 11.8")
    ver_major, ver_minor = 11, 0
    try:
        out = subprocess.check_output([nvcc_path, "--version"], text=True, stderr=subprocess.STDOUT)
        m = re.search(r"release\s+(\d+)\.(\d+)", out)
        if m:
            ver_major, ver_minor = int(m.group(1)), int(m.group(2))
    except Exception:
        pass

    return {
        "nvcc": nvcc_path,
        "include_dir": include_dir,
        "lib_dir": lib_dir,
        "version": (ver_major, ver_minor),
    }


def _cuda_gencode_args(cuda_version):
    """Build nvcc -gencode flags (supports CHERAB_CUDA_ARCH=70,80 override)."""
    env_arches = os.environ.get("CHERAB_CUDA_ARCH", "").strip()
    if env_arches:
        arches = [a.strip().replace("sm_", "") for a in env_arches.split(",") if a.strip()]
    else:
        arches = ["70", "75", "80", "86"]
        if cuda_version >= (11, 8):
            arches.extend(["89", "90"])

    flags = []
    for arch in arches:
        flags.append(f"-gencode=arch=compute_{arch},code=sm_{arch}")
    # Embed PTX for the highest arch for forward compatibility on newer GPUs
    top_arch = arches[-1]
    flags.append(f"-gencode=arch=compute_{top_arch},code=compute_{top_arch}")
    return flags


_CUDA_INFO = _find_cuda_toolkit()


class BuildExt(_build_ext):
    """Allow compiling Objective-C++ (.mm) on macOS and CUDA (.cu) on Linux."""

    def build_extensions(self):
        if sys.platform == "darwin" and ".mm" not in self.compiler.src_extensions:
            self.compiler.src_extensions.append(".mm")

        if _CUDA_INFO is not None:
            if ".cu" not in self.compiler.src_extensions:
                self.compiler.src_extensions.append(".cu")

            nvcc = _CUDA_INFO["nvcc"]
            orig_compile = self.compiler._compile

            def _compile_with_nvcc(obj, src, ext, cc_args, extra_postargs, pp_opts):
                if ext == ".cu":
                    cmd = [nvcc, "-c", src, "-o", obj]
                    cmd.extend(pp_opts)
                    cmd.extend(extra_postargs)
                    self.spawn(cmd)
                else:
                    orig_compile(obj, src, ext, cc_args, extra_postargs, pp_opts)

            self.compiler._compile = _compile_with_nvcc

        super().build_extensions()

if sys.platform != "win32":
    try:
        multiprocessing.set_start_method('fork')
    except RuntimeError:
        pass

force = False
profile = False
line_profile = False
install_rates = False

if "--force" in sys.argv:
    force = True
    del sys.argv[sys.argv.index("--force")]

if "--profile" in sys.argv:
    profile = True
    del sys.argv[sys.argv.index("--profile")]

if "--line-profile" in sys.argv:
    line_profile = True
    del sys.argv[sys.argv.index("--line-profile")]

if "--install-rates" in sys.argv:
    install_rates = True
    del sys.argv[sys.argv.index("--install-rates")]

source_paths = ["cherab", "demos"]
compilation_includes = [".", numpy.get_include()]
compilation_args = ["-O3", "-Wno-unreachable-code-fallthrough"]
cython_directives = {"language_level": 3}
macros = [("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")]
setup_path = path.dirname(path.abspath(__file__))
num_processes = int(os.getenv("CHERAB_NCPU", "-1"))
if num_processes == -1:
    num_processes = multiprocessing.cpu_count()

if line_profile:
    compilation_args.append("-DCYTHON_TRACE=1")
    compilation_args.append("-DCYTHON_TRACE_NOGIL=1")
    cython_directives["linetrace"] = True
if profile:
    cython_directives["profile"] = True


extensions = []
for package in source_paths:
    for root, dirs, files in os.walk(path.join(setup_path, package)):
        for file in files:
            if path.splitext(file)[1] == ".pyx":
                pyx_file = path.relpath(path.join(root, file), setup_path)
                module = path.splitext(pyx_file)[0].replace("/", ".")
                extensions.append(
                    Extension(
                        module,
                        [pyx_file],
                        include_dirs=compilation_includes,
                        extra_compile_args=compilation_args,
                        define_macros=macros,
                    ),
                )


# generate .c files from .pyx
extensions = cythonize(
    extensions,
    nthreads=num_processes,
    force=force,
    compiler_directives=cython_directives,
)

# Optional Apple Metal GPU ray-tracing backend (macOS only)
if sys.platform == "darwin" and path.exists(path.join(setup_path, "cherab/core/gpu/metal_backend.mm")):
    extensions.append(
        Extension(
            "cherab.core.gpu._metal_backend",
            ["cherab/core/gpu/metal_backend.mm"],
            include_dirs=compilation_includes,
            language="c++",
            extra_compile_args=["-std=c++17", "-O3", "-fobjc-arc", "-ObjC++"],
            extra_link_args=["-framework", "Metal", "-framework", "Foundation"],
            define_macros=macros,
        )
    )

# Optional NVIDIA CUDA GPU ray-tracing backend (Linux with nvcc)
if _CUDA_INFO is not None and path.exists(path.join(setup_path, "cherab/core/gpu/cuda/cuda_backend.cu")):
    cuda_compile_args = [
        "-O3",
        "-std=c++17",
        "--compiler-options", "-fPIC,-Wno-unused-function",
        *_cuda_gencode_args(_CUDA_INFO["version"]),
    ]
    extensions.append(
        Extension(
            "cherab.core.gpu._cuda_backend",
            ["cherab/core/gpu/cuda/cuda_backend.cu"],
            include_dirs=compilation_includes + [
                _CUDA_INFO["include_dir"],
                "cherab/core/gpu/cuda",
            ],
            library_dirs=[_CUDA_INFO["lib_dir"]],
            libraries=["cudart"],
            language="c++",
            extra_compile_args=cuda_compile_args,
            extra_link_args=[f"-Wl,-rpath,{_CUDA_INFO['lib_dir']}"],
            define_macros=macros,
        )
    )

# Include demos in a separate directory in the distribution as data_files.
demo_parent_path = Path("share/cherab/demos/core")
data_files = defaultdict(list)
demos_source = Path("demos")
for item in demos_source.rglob("*"):
    if item.is_file():
        install_dir = demo_parent_path / item.parent.relative_to(demos_source)
        data_files[str(install_dir)].append(str(item))
data_files = list(data_files.items())

# parse the package version number
with open(path.join(path.dirname(__file__), "cherab/core/VERSION")) as version_file:
    version = version_file.read().strip()

with open("README.md") as f:
    long_description = f.read()

setup(
    name="cherab",
    version=version,
    license="EUPL 1.1",
    description="Cherab spectroscopy framework",
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Education",
        "Intended Audience :: Developers",
        "Natural Language :: English",
        "Operating System :: POSIX :: Linux",
        "Operating System :: MacOS",
        "Programming Language :: Cython",
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Physics",
    ],
    url="https://github.com/cherab",
    project_urls=dict(
        Tracker="https://github.com/cherab/core/issues",
        Documentation="https://cherab.github.io/documentation/",
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    # Support Python versions where Raysect wheels are available.
    requires_python=">=3.9",
    install_requires=[
        "numpy>=2.0",
        "scipy",
        "matplotlib",
        "raysect @ git+https://github.com/gronchi/raysect.git@feature/polarized-stokes-transport",
    ],
    extras_require={
        # Running ./dev/build_docs.sh runs setup.py, which requires cython.
        "docs": ["cython~=3.1", "sphinx", "sphinx-rtd-theme", "sphinx-tabs"],
    },
    packages=find_namespace_packages(include=["cherab*"]),
    package_data={"": [
        "**/*.pyx", "**/*.pxd",  # Needed to build Cython extensions.
        "**/*.json", "**/*.cl", "**/*.npy", "**/*.obj", "**/*.metal", "**/*.cu", "**/*.cuh",  # Supplementary data
    ],
                  "cherab.core": ["VERSION"],  # Used to determine version at run time
    },
    data_files=data_files,
    zip_safe=False,
    ext_modules=extensions,
    cmdclass={"build_ext": BuildExt},
    options=dict(
        build_ext={"parallel": num_processes},
    ),
)

# setup a rate repository with common rates
if install_rates:
    try:
        from cherab.openadas import repository

        repository.populate()
    except ImportError:
        pass
