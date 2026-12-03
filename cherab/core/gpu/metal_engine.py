"""
Drop-in Raysect ``RenderEngine`` powered by Apple Metal hardware ray tracing.

Supports:
- ``PinholeCamera`` with ``PowerPipeline2D`` / ``RadiancePipeline2D``
- ``FibreOptic`` and ``SightLine`` with ``PowerPipeline0D`` / ``RadiancePipeline0D``
  (including ``cherab.tools.spectroscopy.Polychromator`` multi-filter arrays)
- Instanced 3D ``Mesh`` walls (``AbsorbingSurface``, ``RoughConductor``,
  ``Conductor``, ``Lambert``)
- Axisymmetric 2D piecewise-constant ``PlasmaMaterial`` with
  ``TotalRadiatedPower``, ``ExcitationLine``, ``RecombinationLine``,
  ``ThermalCXLine``, and ``Bremsstrahlung``
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings

import numpy as np

from raysect.core import Point3D, Vector3D
from raysect.core.workflow import MulticoreEngine, RenderEngine
from raysect.optical.colour import resample_ciexyz
from raysect.optical.observer.imaging.pinhole import PinholeCamera
from raysect.optical.observer.nonimaging.fibreoptic import FibreOptic
from raysect.optical.observer.nonimaging.sightline import SightLine
from raysect.optical.observer.pipeline.mono.power import PowerPipeline0D, PowerPipeline2D
from raysect.optical.observer.pipeline.mono.radiance import RadiancePipeline0D, RadiancePipeline2D
from raysect.optical.observer.pipeline.rgb import RGBPipeline2D
from raysect.optical.observer.pipeline.spectral.power import SpectralPowerPipeline0D, SpectralPowerPipeline2D
from raysect.optical.observer.pipeline.spectral.radiance import SpectralRadiancePipeline0D, SpectralRadiancePipeline2D

from cherab.core.gpu._scene_extract import (
    bake_radfunc_emissivity,
    beam_state_key,
    bulk_update_observer_stats,
    bulk_update_power_pipeline_2d,
    bulk_update_power_pipeline_2d_coords,
    bulk_update_rgb_pipeline_2d,
    bulk_update_rgb_pipeline_2d_xyz,
    bulk_update_spectral_pipeline_2d,
    extract_power_pipeline0d_filter,
    extract_power_pipeline_filter,
    is_plasma_cache_valid,
    plasma_state_key,
    update_power_pipeline_0d,
)
from cherab.core.gpu.scene_compiler import (
    CompiledChannelData,
    CompiledGPUScene,
    CompiledOpticalSlice,
    CompiledOpticalSpectrum,
    CompiledSpectralData,
    GPUSceneCompiler,
    UnsupportedGPUSceneError,
    world_topology_key,
)

try:
    from cherab.core.gpu import _metal_backend
except ImportError:
    _metal_backend = None

try:
    from cherab.core.gpu import _cuda_backend
except ImportError:
    _cuda_backend = None


_SHADER_PATH = Path(__file__).resolve().parent / "shaders" / "plasma_trace.metal"
_SPECTRAL_SHADER_PATH = Path(__file__).resolve().parent / "shaders" / "spectral_trace.metal"
_OPTICAL_SHADER_PATH = Path(__file__).resolve().parent / "shaders" / "optical_trace.metal"
_STOKES_SHADER_PATH = Path(__file__).resolve().parent / "shaders" / "stokes_trace.metal"

OBS_PINHOLE = 0
OBS_FIBREOPTIC = 1
OBS_SIGHTLINE = 2


def is_metal_available() -> bool:
    """Return True if the native Apple Metal ray-tracing backend is available."""
    return _metal_backend is not None and bool(_metal_backend.is_available())


def metal_device_info() -> Optional[dict]:
    """Return a dict describing the active Metal GPU, or None if unavailable."""
    if _metal_backend is None:
        return None
    return _metal_backend.device_info()


def is_cuda_available() -> bool:
    """Return True if the native NVIDIA CUDA ray-tracing backend is available."""
    return _cuda_backend is not None and bool(_cuda_backend.is_available())


def cuda_device_info() -> Optional[dict]:
    """Return a dict describing the active CUDA GPU, or None if unavailable."""
    if _cuda_backend is None:
        return None
    return _cuda_backend.device_info()


def is_gpu_available() -> bool:
    """Return True if any native GPU ray-tracing backend (Metal or CUDA) is available."""
    return is_metal_available() or is_cuda_available()


def gpu_device_info() -> Optional[dict]:
    """Return device info dict for the active GPU backend (Metal or CUDA), or None."""
    if is_metal_available():
        return metal_device_info()
    if is_cuda_available():
        return cuda_device_info()
    return None


def _load_shader_source() -> str:
    return _SHADER_PATH.read_text(encoding="utf-8")


def _load_spectral_shader_source() -> str:
    return _SPECTRAL_SHADER_PATH.read_text(encoding="utf-8")


def _load_optical_shader_source() -> str:
    return _OPTICAL_SHADER_PATH.read_text(encoding="utf-8")


def _load_stokes_shader_source() -> str:
    return _STOKES_SHADER_PATH.read_text(encoding="utf-8")


_world_topology_key = world_topology_key


def _radfunc_state_key(rf: Dict) -> Tuple:
    """Fast content fingerprint for RadiationFunction backing data (catches in-place array edits)."""
    f2d = rf["f2d"]
    arr = getattr(f2d, "_grid_data", None)
    if arr is None:
        arr = getattr(f2d, "_triangle_data", None)
    if arr is None:
        for obj in (f2d, getattr(f2d, "_mesh", None)):
            if obj is not None and hasattr(obj, "__getstate__"):
                try:
                    st = obj.__getstate__()
                    if isinstance(st, tuple) and st and isinstance(st[0], np.ndarray):
                        arr = st[0]
                        break
                except Exception:
                    pass
    if isinstance(arr, np.ndarray):
        c_arr = np.ascontiguousarray(arr)
        digest = hashlib.blake2b(memoryview(c_arr), digest_size=16).digest()
        return (id(f2d), arr.shape, str(arr.dtype), digest)
    vals = bake_radfunc_emissivity(f2d, rf["kd"], rf["cell_map"])
    digest = hashlib.blake2b(memoryview(vals), digest_size=16).digest()
    return (id(f2d), vals.shape, digest)


def _sf_probe_key(sf) -> Tuple:
    if sf is None:
        return (None,)
    if hasattr(sf, "sample"):
        return (id(sf), sf.sample(400.0, 700.0, 3).tobytes())
    return (id(sf), repr(sf))


def _surface_materials_state_key(materials) -> Tuple:
    """Fast fingerprint of mutable surface Material properties (scale, albedo, n/k, transmission)."""
    items = []
    for mat in materials:
        cls_name = type(mat).__name__
        if cls_name == "UniformSurfaceEmitter":
            items.append((id(mat), float(mat.scale), _sf_probe_key(mat.emission_spectrum)))
        elif cls_name == "RoughConductor":
            items.append((id(mat), float(mat.roughness), _sf_probe_key(mat.index), _sf_probe_key(mat.extinction)))
        elif cls_name == "Conductor":
            items.append((id(mat), _sf_probe_key(mat.index), _sf_probe_key(mat.extinction)))
        elif cls_name == "Dielectric":
            items.append(
                (id(mat), _sf_probe_key(mat.index), _sf_probe_key(mat.transmission), _sf_probe_key(mat.external_index))
            )
        elif cls_name == "Lambert":
            refl = getattr(mat, "reflectivity", getattr(mat, "albedo", None))
            items.append((id(mat), _sf_probe_key(refl)))
        else:
            items.append((id(mat),))
    return tuple(items)


class MetalEngine(RenderEngine):
    """
    Apple Metal GPU ray-tracing RenderEngine for Raysect/CHERAB observers.

    Supports ``PinholeCamera``, ``FibreOptic``, and ``SightLine`` (including
    ``Polychromator`` multi-filter arrays) observing instanced 3D ``Mesh`` walls
    and axisymmetric 2D ``PlasmaMaterial`` volumes. Unsupported configurations
    transparently fall back to ``MulticoreEngine`` when ``fallback=True``.

    Parameters
    ----------
    batch_spp : int, optional
        Maximum samples per pixel dispatched per Metal command buffer for 2D
        cameras (default=64; further capped automatically for high resolutions
        to stay below macOS GPU interactivity watchdog timeouts).
    batch_samples_0d : int, optional
        Maximum ray samples dispatched per Metal command buffer for 0D observers
        like ``FibreOptic`` and ``SightLine`` (default=32768).
    grid_dim : int, optional
        Resolution of the 2D uniform CSR grid overlaid on the axisymmetric
        plasma mesh (default=128).
    seed : int or None, optional
        Fixed RNG seed for reproducible renders. When ``None`` (default), a
        fresh random seed is generated per ``observe()`` call.
    fallback : bool, optional
        If ``True`` (default), transparently fall back to ``MulticoreEngine``
        when Metal is unavailable or the scene uses unsupported features.
        If ``False``, raise ``UnsupportedGPUSceneError`` / ``RuntimeError``.
    fallback_engine : RenderEngine or None, optional
        Custom fallback engine instance (defaults to ``MulticoreEngine()``).
    allow_channel_avg : bool, optional
        Allow collapsing broadband (>5% optical constant variation) reflective
        materials into filter-weighted channel averages when ``bins > 16``
        (default=False). Narrowband polychromator filters pass automatically.
    allow_doppler_band_avg : bool, optional
        Skip the 1% directional isotropy guard for Doppler/Zeeman-shifted line
        emission across narrow filters (default=False).
    """

    _backend_name: str = "Metal"
    _needs_shader_source: bool = True

    def _resolve_backend(self):
        return _metal_backend

    def _is_backend_available(self) -> bool:
        return self._backend is not None and bool(self._backend.is_available())

    def __init__(
        self,
        batch_spp: int = 64,
        batch_samples_0d: int = 32768,
        grid_dim: int = 128,
        seed: Optional[int] = None,
        fallback: bool = True,
        fallback_engine: Optional[RenderEngine] = None,
        allow_channel_avg: bool = False,
        allow_doppler_band_avg: bool = False,
        hero_wavelength: bool = True,
    ):
        self._backend = self._resolve_backend()
        self.batch_spp = max(1, int(batch_spp))
        self.batch_samples_0d = max(256, int(batch_samples_0d))
        self.grid_dim = max(8, int(grid_dim))
        self.seed = seed
        self.fallback = bool(fallback)
        self.allow_channel_avg = bool(allow_channel_avg)
        self.allow_doppler_band_avg = bool(allow_doppler_band_avg)
        self.hero_wavelength = bool(hero_wavelength)
        self._fallback_engine = fallback_engine
        self._compiler = GPUSceneCompiler(grid_dim=self.grid_dim)
        if self._needs_shader_source:
            self._shader_src: Optional[str] = None
            self._spectral_shader_src: Optional[str] = None
            self._optical_shader_src: Optional[str] = None
            self._stokes_shader_src: Optional[str] = None
        else:
            self._shader_src = ""
            self._spectral_shader_src = ""
            self._optical_shader_src = ""
            self._stokes_shader_src = ""

        # Level 1 cache: world topology -> (metal_handle, CompiledGPUScene)
        self._geom_cache: Dict[Tuple, Tuple[object, CompiledGPUScene]] = {}
        # Level 2 cache: (topology_key, wl_key, filter_keys) -> CompiledChannelData
        self._channel_cache: Dict[Tuple, CompiledChannelData] = {}
        # Level 2 spectral cache: (topology_key, wl_key) -> CompiledSpectralData
        self._spectral_cache: Dict[Tuple, CompiledSpectralData] = {}
        # Level 2 optical slice cache: (topology_key, w0, w1) -> CompiledOpticalSlice
        self._optical_slice_cache: Dict[Tuple, CompiledOpticalSlice] = {}
        # Level 2 optical full-spectrum cache: (topology_key, w0, w1, n_bins) -> CompiledOpticalSpectrum
        self._optical_spectrum_cache: Dict[Tuple, CompiledOpticalSpectrum] = {}
        self._optical_imp_uploaded: set = set()
        # Track which channel/spectral key is currently uploaded in each metal handle
        self._active_channel_key: Dict[Tuple, Tuple] = {}
        # Track last-baked plasma, beam, RadiationFunction & surface material fingerprints
        self._plasma_state_cache: Dict[Tuple, bytes] = {}
        self._beam_state_cache: Dict[Tuple, Tuple] = {}
        self._radfunc_state_cache: Dict[Tuple, Tuple] = {}
        self._material_state_cache: Dict[Tuple, Tuple] = {}
        # Track last topology key per world id so moved geometry evicts stale GPU handles
        self._world_last_topo: Dict[int, Tuple] = {}
        # Track owning PID to discard inherited GPU handles safely after fork()
        self._pid: int = os.getpid()
        # Cache uint32 task coordinate array across spectral slices of the same observe() pass
        self._tasks_cache_key: Optional[Tuple[int, int]] = None
        self._tasks_cache_arr: Optional[np.ndarray] = None
        # Deterministic pass counter so repeated observe() passes with fixed seed stay independent
        self._pass_counter: int = 0

    def _ensure_same_pid(self):
        cur_pid = os.getpid()
        if cur_pid != self._pid:
            self.clear_cache()
            self._pid = cur_pid

    def _evict_topology_entry(self, old_key: Tuple):
        self._geom_cache.pop(old_key, None)
        self._active_channel_key.pop(old_key, None)
        self._plasma_state_cache.pop(old_key, None)
        self._beam_state_cache.pop(old_key, None)
        self._radfunc_state_cache.pop(old_key, None)
        self._material_state_cache.pop(old_key, None)
        self._optical_imp_uploaded.discard(old_key)
        for cache in (
            self._channel_cache,
            self._spectral_cache,
            self._optical_slice_cache,
            self._optical_spectrum_cache,
        ):
            for k in [k for k in cache if k[0] == old_key]:
                del cache[k]

    def _track_world_topology(self, world, topo_key: Tuple):
        wid = id(world)
        prev_key = self._world_last_topo.get(wid)
        if prev_key is not None and prev_key != topo_key:
            self._evict_topology_entry(prev_key)
        self._world_last_topo[wid] = topo_key

    def clear_cache(self):
        """Release cached GPU acceleration structures and channel/spectral tables."""
        self._geom_cache.clear()
        self._channel_cache.clear()
        self._spectral_cache.clear()
        self._optical_slice_cache.clear()
        self._optical_spectrum_cache.clear()
        self._optical_imp_uploaded.clear()
        self._active_channel_key.clear()
        self._plasma_state_cache.clear()
        self._beam_state_cache.clear()
        self._radfunc_state_cache.clear()
        self._material_state_cache.clear()
        self._world_last_topo.clear()
        self._tasks_cache_key = None
        self._tasks_cache_arr = None

    def _get_fallback_engine(self) -> RenderEngine:
        if self._fallback_engine is None:
            self._fallback_engine = MulticoreEngine()
        return self._fallback_engine

    def _fallback_or_raise(
        self,
        reason: str,
        exc: Exception,
        tasks,
        render,
        update,
        render_args,
        render_kwargs,
        update_args,
        update_kwargs,
        quiet: bool = False,
    ):
        if not self.fallback:
            raise exc
        if not quiet:
            warnings.warn(
                f"{type(self).__name__} falling back to CPU MulticoreEngine: {reason}",
                RuntimeWarning,
                stacklevel=3,
            )
        return self._get_fallback_engine().run(
            tasks,
            render,
            update,
            render_args=render_args,
            render_kwargs=render_kwargs,
            update_args=update_args,
            update_kwargs=update_kwargs,
        )

    def _invalidate_if_materials_changed(self, topo_key: Tuple, compiled_geom: CompiledGPUScene):
        cur_mat_state = _surface_materials_state_key(compiled_geom.materials)
        prev = self._material_state_cache.get(topo_key)
        if prev is not None and prev != cur_mat_state:
            for cache in (
                self._channel_cache,
                self._spectral_cache,
                self._optical_slice_cache,
                self._optical_spectrum_cache,
            ):
                for k in [k for k in cache if k[0] == topo_key]:
                    del cache[k]
            self._active_channel_key.pop(topo_key, None)
        self._material_state_cache[topo_key] = cur_mat_state

    def _prepare_scene_and_channels(
        self,
        world,
        template,
        unique_filters: List[np.ndarray],
        filter_keys: Tuple[bytes, ...],
    ) -> Tuple[object, CompiledChannelData]:
        self._ensure_same_pid()
        topo_key = _world_topology_key(world)
        self._track_world_topology(world, topo_key)
        wl_key = (float(template.min_wavelength), float(template.max_wavelength), int(template.bins))
        chan_key = (topo_key, wl_key, filter_keys)

        # 1. Geometry + BLAS/TLAS (cached across observers & filter sets)
        geom_entry = self._geom_cache.get(topo_key)
        need_build_handle = False
        if geom_entry is None:
            compiled_geom = self._compiler.compile_geometry(world)
            need_build_handle = True
            handle = None
        else:
            handle, compiled_geom = geom_entry

        # 2. Check plasma, RadiationFunction & surface material invalidation -> clear caches
        self._invalidate_if_materials_changed(topo_key, compiled_geom)
        pm = compiled_geom.plasma_material
        rf = compiled_geom.radfunc_info
        cur_plasma_state = plasma_state_key(pm) if pm is not None else None
        plasma_invalidated = pm is not None and (
            not is_plasma_cache_valid(pm) or self._plasma_state_cache.get(topo_key) != cur_plasma_state
        )
        cur_rf_state = _radfunc_state_key(rf) if rf is not None else None
        radfunc_invalidated = rf is not None and (self._radfunc_state_cache.get(topo_key) != cur_rf_state)
        if plasma_invalidated or radfunc_invalidated:
            for k in [k for k in self._channel_cache if k[0] == topo_key]:
                del self._channel_cache[k]
            for k in [k for k in self._spectral_cache if k[0] == topo_key]:
                del self._spectral_cache[k]
            self._active_channel_key.pop(topo_key, None)

        # 3. Compile or fetch spectral channel tables (materials + plasma emissivity)
        chan_data = self._channel_cache.get(chan_key)
        if chan_data is None:
            chan_data = self._compiler.compile_channels(
                compiled_geom,
                wl_key[0],
                wl_key[1],
                wl_key[2],
                unique_filters,
                allow_channel_avg=self.allow_channel_avg,
                allow_doppler_band_avg=self.allow_doppler_band_avg,
            )
            self._channel_cache[chan_key] = chan_data
            if pm is not None:
                self._plasma_state_cache[topo_key] = cur_plasma_state
            if rf is not None:
                self._radfunc_state_cache[topo_key] = cur_rf_state

        # 4. Build Metal handle (if first time) or update channel buffers in-place
        active_tag = ("chan", chan_key)
        if need_build_handle:
            if self._shader_src is None:
                self._shader_src = _load_shader_source()
            plasma_dict = compiled_geom.plasma
            if plasma_dict is not None and chan_data.tri_emissivity is not None:
                plasma_dict = dict(plasma_dict)
                plasma_dict["tri_emissivity"] = chan_data.tri_emissivity
            handle = self._backend.build_scene(
                self._shader_src,
                compiled_geom.meshes,
                compiled_geom.inst_transforms,
                compiled_geom.inst_normal_matrices,
                compiled_geom.inst_meta,
                compiled_geom.mat_types,
                compiled_geom.mat_roughness,
                chan_data.mat_nk_offsets,
                chan_data.nk_table,
                plasma_dict,
            )
            self._geom_cache[compiled_geom.topology_key] = (handle, compiled_geom)
            self._active_channel_key[compiled_geom.topology_key] = active_tag
        elif self._active_channel_key.get(topo_key) != active_tag:
            self._backend.update_channels(
                handle,
                chan_data.mat_nk_offsets,
                chan_data.nk_table,
                chan_data.tri_emissivity,
            )
            self._active_channel_key[topo_key] = active_tag

        return handle, chan_data

    def _prepare_scene_and_spectral(self, world, template, allow_optical: bool = False) -> Tuple[object, CompiledSpectralData]:
        self._ensure_same_pid()
        topo_key = _world_topology_key(world)
        self._track_world_topology(world, topo_key)
        wl_key = (float(template.min_wavelength), float(template.max_wavelength), int(template.bins))
        spec_key = (topo_key, wl_key)

        geom_entry = self._geom_cache.get(topo_key)
        need_build_handle = False
        if geom_entry is None:
            compiled_geom = self._compiler.compile_geometry(world)
            need_build_handle = True
            handle = None
        else:
            handle, compiled_geom = geom_entry

        self._invalidate_if_materials_changed(topo_key, compiled_geom)
        pm = compiled_geom.plasma_material
        bms = compiled_geom.beam_materials
        rf = compiled_geom.radfunc_info
        cur_plasma_state = plasma_state_key(pm) if pm is not None else None
        plasma_invalidated = pm is not None and (
            not is_plasma_cache_valid(pm) or self._plasma_state_cache.get(topo_key) != cur_plasma_state
        )
        cur_beam_state = tuple(beam_state_key(bm) for bm in bms) if bms else ()
        beam_invalidated = bool(bms) and (self._beam_state_cache.get(topo_key) != cur_beam_state)
        cur_rf_state = _radfunc_state_key(rf) if rf is not None else None
        radfunc_invalidated = rf is not None and (self._radfunc_state_cache.get(topo_key) != cur_rf_state)
        if plasma_invalidated or beam_invalidated or radfunc_invalidated:
            for k in [k for k in self._channel_cache if k[0] == topo_key]:
                del self._channel_cache[k]
            for k in [k for k in self._spectral_cache if k[0] == topo_key]:
                del self._spectral_cache[k]
            self._active_channel_key.pop(topo_key, None)

        spec_data = self._spectral_cache.get(spec_key)
        if spec_data is None:
            spec_data = self._compiler.compile_spectral(
                compiled_geom, wl_key[0], wl_key[1], wl_key[2], allow_optical=allow_optical
            )
            self._spectral_cache[spec_key] = spec_data
            if pm is not None:
                self._plasma_state_cache[topo_key] = cur_plasma_state
            if bms:
                # Re-capture state after compile_spectral populates attenuator caches
                self._beam_state_cache[topo_key] = tuple(beam_state_key(bm) for bm in bms)
            if rf is not None:
                self._radfunc_state_cache[topo_key] = cur_rf_state

        if need_build_handle:
            if self._shader_src is None:
                self._shader_src = _load_shader_source()
            handle = self._backend.build_scene(
                self._shader_src,
                compiled_geom.meshes,
                compiled_geom.inst_transforms,
                compiled_geom.inst_normal_matrices,
                compiled_geom.inst_meta,
                compiled_geom.mat_types,
                compiled_geom.mat_roughness,
                spec_data.mat_nk_offsets,
                spec_data.nk_table,
                compiled_geom.plasma,
            )
            self._geom_cache[compiled_geom.topology_key] = (handle, compiled_geom)

        active_tag = ("spec", spec_key)
        if self._active_channel_key.get(topo_key) != active_tag:
            if self._spectral_shader_src is None:
                self._spectral_shader_src = _load_spectral_shader_source()
            self._backend.upload_spectral_data(
                handle,
                self._spectral_shader_src,
                spec_data.mat_nk_offsets,
                spec_data.nk_table,
                spec_data.plasma_spectral,
                spec_data.beam_spectral,
            )
            self._active_channel_key[topo_key] = active_tag

        return handle, spec_data

    def _prepare_scene_for_optical(
        self, world, min_wl: float, max_wl: float
    ) -> Tuple[object, CompiledGPUScene, CompiledOpticalSlice]:
        self._ensure_same_pid()
        topo_key = _world_topology_key(world)
        self._track_world_topology(world, topo_key)
        geom_entry = self._geom_cache.get(topo_key)
        need_build_handle = False
        if geom_entry is None:
            compiled_geom = self._compiler.compile_geometry(world)
            need_build_handle = True
            handle = None
        else:
            handle, compiled_geom = geom_entry

        if (
            compiled_geom.plasma_material is not None
            or compiled_geom.beam_materials
            or compiled_geom.radfunc_info is not None
        ):
            raise UnsupportedGPUSceneError(
                "Optical/RGB dispersive GPU kernel does not currently combine PlasmaMaterial/BeamMaterial/RadiationFunction volumes "
                "with Dielectric/RGB pipelines."
            )

        self._invalidate_if_materials_changed(topo_key, compiled_geom)
        slice_key = (topo_key, float(min_wl), float(max_wl))
        opt_slice = self._optical_slice_cache.get(slice_key)
        if opt_slice is None:
            opt_slice = self._compiler.compile_optical_slice(compiled_geom, float(min_wl), float(max_wl))
            self._optical_slice_cache[slice_key] = opt_slice

        if need_build_handle:
            if self._shader_src is None:
                self._shader_src = _load_shader_source()
            dummy_nk_off = np.zeros(len(compiled_geom.materials), dtype=np.uint32)
            dummy_nk_tbl = np.zeros((1, 2), dtype=np.float32)
            handle = self._backend.build_scene(
                self._shader_src,
                compiled_geom.meshes,
                compiled_geom.inst_transforms,
                compiled_geom.inst_normal_matrices,
                compiled_geom.inst_meta,
                compiled_geom.mat_types,
                compiled_geom.mat_roughness,
                dummy_nk_off,
                dummy_nk_tbl,
                None,
            )
            self._geom_cache[compiled_geom.topology_key] = (handle, compiled_geom)

        active_tag = ("opt", slice_key)
        if self._active_channel_key.get(topo_key) != active_tag:
            if self._optical_shader_src is None:
                self._optical_shader_src = _load_optical_shader_source()
            imp_arg = (
                compiled_geom.importance_spheres
                if topo_key not in self._optical_imp_uploaded
                else None
            )
            self._backend.upload_optical_data(
                handle,
                self._optical_shader_src,
                imp_arg,
                opt_slice.mat_types,
                opt_slice.mat_flags,
                opt_slice.mat_params,
            )
            self._optical_imp_uploaded.add(topo_key)
            self._active_channel_key[topo_key] = active_tag

        return handle, compiled_geom, opt_slice

    def _prepare_scene_for_optical_spectrum(
        self, world, min_wl: float, max_wl: float, n_bins: int, sens: float, xyz_weights_f32: np.ndarray
    ) -> Tuple[object, CompiledGPUScene, CompiledOpticalSpectrum]:
        self._ensure_same_pid()
        topo_key = _world_topology_key(world)
        self._track_world_topology(world, topo_key)
        geom_entry = self._geom_cache.get(topo_key)
        need_build_handle = False
        if geom_entry is None:
            compiled_geom = self._compiler.compile_geometry(world)
            need_build_handle = True
            handle = None
        else:
            handle, compiled_geom = geom_entry

        if (
            compiled_geom.plasma_material is not None
            or compiled_geom.beam_materials
            or compiled_geom.radfunc_info is not None
        ):
            raise UnsupportedGPUSceneError(
                "Optical/RGB dispersive GPU kernel does not currently combine PlasmaMaterial/BeamMaterial/RadiationFunction volumes "
                "with Dielectric/RGB pipelines."
            )

        self._invalidate_if_materials_changed(topo_key, compiled_geom)
        spec_key = (topo_key, float(min_wl), float(max_wl), int(n_bins))
        opt_spec = self._optical_spectrum_cache.get(spec_key)
        if opt_spec is None:
            opt_spec = self._compiler.compile_optical_spectrum(
                compiled_geom, float(min_wl), float(max_wl), int(n_bins)
            )
            self._optical_spectrum_cache[spec_key] = opt_spec

        if need_build_handle:
            if self._shader_src is None:
                self._shader_src = _load_shader_source()
            dummy_nk_off = np.zeros(len(compiled_geom.materials), dtype=np.uint32)
            dummy_nk_tbl = np.zeros((1, 2), dtype=np.float32)
            handle = self._backend.build_scene(
                self._shader_src,
                compiled_geom.meshes,
                compiled_geom.inst_transforms,
                compiled_geom.inst_normal_matrices,
                compiled_geom.inst_meta,
                compiled_geom.mat_types,
                compiled_geom.mat_roughness,
                dummy_nk_off,
                dummy_nk_tbl,
                None,
            )
            self._geom_cache[compiled_geom.topology_key] = (handle, compiled_geom)

        active_tag = ("opt_hero4", spec_key, float(sens))
        if self._active_channel_key.get(topo_key) != active_tag:
            if self._optical_shader_src is None:
                self._optical_shader_src = _load_optical_shader_source()
            imp_arg = (
                compiled_geom.importance_spheres
                if topo_key not in self._optical_imp_uploaded
                else None
            )
            self._backend.upload_optical_spectrum(
                handle,
                self._optical_shader_src,
                imp_arg,
                opt_spec.mat_meta,
                opt_spec.mat_spec_params,
                xyz_weights_f32,
            )
            self._optical_imp_uploaded.add(topo_key)
            self._active_channel_key[topo_key] = active_tag

        return handle, compiled_geom, opt_spec

    def _get_tasks_coords_u32(self, tasks) -> np.ndarray:
        key = (id(tasks), len(tasks))
        if self._tasks_cache_key == key and self._tasks_cache_arr is not None:
            return self._tasks_cache_arr
        arr = np.ascontiguousarray(tasks, dtype=np.uint32)
        self._tasks_cache_key = key
        self._tasks_cache_arr = arr
        return arr

    def _make_seed(self, slice_id: int) -> int:
        if int(slice_id) == 0:
            self._pass_counter += 1
        if self.seed is not None:
            return (
                int(self.seed)
                + int(self._pass_counter) * 1013904223
                + int(slice_id) * 2654435761
            ) & 0xFFFFFFFF
        return int.from_bytes(os.urandom(4), "little")

    def _deduplicate_filters(self, pipelines, slice_id: int, is_0d: bool):
        unique_filters: List[np.ndarray] = []
        filter_key_to_idx: Dict[bytes, int] = {}
        pipe_to_chan: List[int] = []
        filter_keys: List[bytes] = []

        extract_fn = extract_power_pipeline0d_filter if is_0d else extract_power_pipeline_filter
        for pipe in pipelines:
            fw = extract_fn(pipe, slice_id)
            fkey = fw.tobytes()
            if fkey not in filter_key_to_idx:
                filter_key_to_idx[fkey] = len(unique_filters)
                unique_filters.append(fw)
                filter_keys.append(fkey)
            pipe_to_chan.append(filter_key_to_idx[fkey])

        return unique_filters, tuple(filter_keys), pipe_to_chan

    def run(
        self,
        tasks,
        render,
        update,
        render_args=(),
        render_kwargs=None,
        update_args=(),
        update_kwargs=None,
    ):
        render_kwargs = render_kwargs or {}
        update_kwargs = update_kwargs or {}

        observer = getattr(render, "__self__", None)
        quiet = bool(getattr(observer, "quiet", False))

        if not self._is_backend_available():
            msg = f"{self._backend_name} GPU ray tracing is not available on this system."
            return self._fallback_or_raise(
                msg,
                RuntimeError(msg),
                tasks, render, update, render_args, render_kwargs, update_args, update_kwargs,
                quiet=quiet,
            )

        is_pinhole = isinstance(observer, PinholeCamera)
        is_fibre = isinstance(observer, FibreOptic)
        is_sightline = isinstance(observer, SightLine)
        is_0d = is_fibre or is_sightline

        if not (is_pinhole or is_0d):
            err = UnsupportedGPUSceneError(
                f"MetalEngine supports PinholeCamera, FibreOptic, and SightLine "
                f"(got {type(observer).__name__})."
            )
            return self._fallback_or_raise(
                str(err), err,
                tasks, render, update, render_args, render_kwargs, update_args, update_kwargs,
                quiet=quiet,
            )

        pipelines = observer.pipelines
        is_0d_spectral = False
        is_0d_mono = False
        is_pinhole_rgb = False
        is_pinhole_spectral = False
        if is_pinhole:
            is_pinhole_spectral = bool(pipelines) and all(isinstance(p, SpectralPowerPipeline2D) for p in pipelines)
            is_pinhole_rgb = bool(pipelines) and any(isinstance(p, RGBPipeline2D) for p in pipelines)
            valid_pipes = is_pinhole_spectral or (
                bool(pipelines) and all(isinstance(p, (PowerPipeline2D, RGBPipeline2D)) for p in pipelines)
            )
            expected_desc = (
                "PowerPipeline2D / RadiancePipeline2D / RGBPipeline2D / "
                "SpectralPowerPipeline2D / SpectralRadiancePipeline2D"
            )
        else:
            is_0d_mono = bool(pipelines) and all(isinstance(p, PowerPipeline0D) for p in pipelines)
            is_0d_spectral = bool(pipelines) and all(isinstance(p, SpectralPowerPipeline0D) for p in pipelines)
            valid_pipes = is_0d_mono or is_0d_spectral
            expected_desc = "PowerPipeline0D / RadiancePipeline0D / SpectralPowerPipeline0D / SpectralRadiancePipeline0D"

        if not valid_pipes:
            names = [type(p).__name__ for p in pipelines]
            err = UnsupportedGPUSceneError(
                f"MetalEngine supports {expected_desc} pipelines for {type(observer).__name__} "
                f"(got {names})."
            )
            return self._fallback_or_raise(
                str(err), err,
                tasks, render, update, render_args, render_kwargs, update_args, update_kwargs,
                quiet=quiet,
            )

        if len(render_args) < 2:
            err = UnsupportedGPUSceneError("Unexpected render_args passed to MetalEngine.run().")
            return self._fallback_or_raise(
                str(err), err,
                tasks, render, update, render_args, render_kwargs, update_args, update_kwargs,
                quiet=quiet,
            )

        slice_id, template = render_args[0], render_args[1]
        world = observer.root

        to_world = observer.to_root()
        origin = Point3D(0.0, 0.0, 0.0).transform(to_world)
        right = Vector3D(1.0, 0.0, 0.0).transform(to_world)
        up = Vector3D(0.0, 1.0, 0.0).transform(to_world)
        forward = Vector3D(0.0, 0.0, 1.0).transform(to_world)

        run_seed = self._make_seed(slice_id)
        sens = float(observer.sensitivity)

        if is_pinhole:
            nx, ny = observer.pixels
            max_pixels = max(nx, ny)
            image_max_width = 2.0 * math.tan(math.pi / 180.0 * 0.5 * observer.fov)
            image_delta = image_max_width / max_pixels
            image_start_x = 0.5 * nx * image_delta
            image_start_y = 0.5 * ny * image_delta

            # Route 2D Imaging Spectroscopy (SpectralRadiancePipeline2D / SpectralPowerPipeline2D)
            # straight to the warp-cooperative spectral Metal kernel + GPU reduction!
            if is_pinhole_spectral:
                if not tasks:
                    return
                coords_u32 = self._get_tasks_coords_u32(tasks)
                try:
                    handle, spec_data = self._prepare_scene_and_spectral(world, template)
                except UnsupportedGPUSceneError as err:
                    return self._fallback_or_raise(
                        str(err), err,
                        tasks, render, update, render_args, render_kwargs, update_args, update_kwargs,
                        quiet=quiet,
                    )

                spp_2d = int(observer.pixel_samples)
                spec_cam_dict = {
                    "origin": np.array([origin.x, origin.y, origin.z], dtype=np.float32),
                    "right": np.array([right.x, right.y, right.z], dtype=np.float32),
                    "up": np.array([up.x, up.y, up.z], dtype=np.float32),
                    "forward": np.array([forward.x, forward.y, forward.z], dtype=np.float32),
                    "image_start_x": float(image_start_x),
                    "image_start_y": float(image_start_y),
                    "image_delta": float(image_delta),
                    "sensitivity": sens,
                    "spp": spp_2d,
                    "bins": int(spec_data.bins),
                    "min_wavelength": float(spec_data.min_wavelength),
                    "max_wavelength": float(spec_data.max_wavelength),
                    "max_depth": int(template.max_depth),
                    "extinction_min_depth": int(template.extinction_min_depth),
                    "extinction_prob": float(template.extinction_prob),
                    "seed": run_seed,
                }
                mean_2d, var_2d, total_rays = self._backend.render_pinhole_spectral(
                    handle, spec_cam_dict, coords_u32, min(self.batch_spp, 64)
                )
                for pipe in pipelines:
                    p_scale = 1.0 if isinstance(pipe, SpectralRadiancePipeline2D) else sens
                    bulk_update_spectral_pipeline_2d(
                        pipe, slice_id, coords_u32, mean_2d, var_2d, p_scale, spp_2d
                    )
                bulk_update_observer_stats(observer, int(total_rays), len(tasks))
                return

            # Route RGBPipeline2D on PlasmaMaterial / BeamMaterial / RadiationFunction volumes
            # to the spectral Metal kernel with exact 3-channel CIE XYZ GPU filter reduction!
            has_volume_emitter = False
            has_opt_mat = False
            for prim in world.primitives:
                m_name = type(prim.material).__name__
                if m_name in ("PlasmaMaterial", "BeamMaterial", "RadiationFunction") or (
                    m_name == "VolumeTransform" and type(prim.material.material).__name__ == "RadiationFunction"
                ):
                    has_volume_emitter = True
                elif m_name in ("Dielectric", "UniformSurfaceEmitter"):
                    has_opt_mat = True

            if is_pinhole_rgb and has_volume_emitter and not has_opt_mat:
                if not tasks:
                    return
                coords_u32 = self._get_tasks_coords_u32(tasks)
                try:
                    handle, spec_data = self._prepare_scene_and_spectral(world, template)
                except UnsupportedGPUSceneError as err:
                    return self._fallback_or_raise(
                        str(err), err,
                        tasks, render, update, render_args, render_kwargs, update_args, update_kwargs,
                        quiet=quiet,
                    )

                n_bins = int(spec_data.bins)
                w_min = float(spec_data.min_wavelength)
                w_max = float(spec_data.max_wavelength)
                dw = (w_max - w_min) / float(n_bins)
                xyz_table = np.asarray(resample_ciexyz(w_min, w_max, n_bins), dtype=np.float64)

                # Rows 0..2 = CIE (X, Y, Z) weighted by dw * sens; append any co-attached Power/Radiance filters
                filt_rows = [xyz_table[:, 0] * (dw * sens), xyz_table[:, 1] * (dw * sens), xyz_table[:, 2] * (dw * sens)]
                pipe_filt_idx = []
                for p in pipelines:
                    if isinstance(p, RGBPipeline2D):
                        pipe_filt_idx.append(-1)
                    else:
                        pf = extract_power_pipeline_filter(p, slice_id)
                        pipe_filt_idx.append(len(filt_rows))
                        filt_rows.append(pf * dw)
                filter_matrix = np.ascontiguousarray(np.stack(filt_rows, axis=0), dtype=np.float64)

                spp_2d = int(observer.pixel_samples)
                spec_cam_dict = {
                    "origin": np.array([origin.x, origin.y, origin.z], dtype=np.float32),
                    "right": np.array([right.x, right.y, right.z], dtype=np.float32),
                    "up": np.array([up.x, up.y, up.z], dtype=np.float32),
                    "forward": np.array([forward.x, forward.y, forward.z], dtype=np.float32),
                    "image_start_x": float(image_start_x),
                    "image_start_y": float(image_start_y),
                    "image_delta": float(image_delta),
                    "sensitivity": sens,
                    "spp": spp_2d,
                    "bins": n_bins,
                    "min_wavelength": w_min,
                    "max_wavelength": w_max,
                    "max_depth": int(template.max_depth),
                    "extinction_min_depth": int(template.extinction_min_depth),
                    "extinction_prob": float(template.extinction_prob),
                    "seed": run_seed,
                }
                mean_f, var_f, total_rays = self._backend.render_pinhole_spectral(
                    handle, spec_cam_dict, coords_u32, min(self.batch_spp, 64), filter_matrix
                )
                mean_xyz = np.ascontiguousarray(mean_f[:, :3], dtype=np.float64)
                var_xyz = np.ascontiguousarray(var_f[:, :3], dtype=np.float64)
                for p, fidx in zip(pipelines, pipe_filt_idx):
                    if fidx < 0:
                        bulk_update_rgb_pipeline_2d_xyz(p, coords_u32, mean_xyz, var_xyz, 1.0)
                    else:
                        p_sc = 1.0 if isinstance(p, RadiancePipeline2D) else sens
                        bulk_update_power_pipeline_2d_coords(
                            p,
                            coords_u32,
                            np.ascontiguousarray(mean_f[:, fidx], dtype=np.float64),
                            np.ascontiguousarray(var_f[:, fidx], dtype=np.float64),
                            p_sc,
                        )
                bulk_update_observer_stats(observer, int(total_rays), len(tasks))
                return

            # Route RGBPipeline2D (or scenes with Dielectric / UniformSurfaceEmitter) to the
            # dispersive optical Metal kernel (supports active task lists & RGBAdaptiveSampler2D).
            use_optical_kernel = is_pinhole_rgb or has_opt_mat

            if use_optical_kernel:
                if not tasks:
                    return
                coords_u32 = self._get_tasks_coords_u32(tasks)

                # Fast-path: 4-bin Hero-Wavelength spectral tracing for RGBPipeline2D
                # when total spectral_bins >= 4. Traces all 4 wavelengths per ray on
                # non-dispersive surfaces and collapses unbiasedly on dispersive glass.
                all_rgb = all(isinstance(p, RGBPipeline2D) for p in pipelines)
                obs_bins = int(observer.spectral_bins)
                if self.hero_wavelength and all_rgb and obs_bins >= 4:
                    if int(slice_id) > 0:
                        return
                    w_min_full = float(observer.min_wavelength)
                    w_max_full = float(observer.max_wavelength)
                    dw_full = (w_max_full - w_min_full) / float(obs_bins)
                    xyz_full = np.asarray(resample_ciexyz(w_min_full, w_max_full, obs_bins), dtype=np.float64)
                    xyz_w_f32 = np.zeros((obs_bins, 4), dtype=np.float32)
                    xyz_w_f32[:, :3] = (xyz_full * (dw_full * sens)).astype(np.float32)

                    try:
                        handle, _, _ = self._prepare_scene_for_optical_spectrum(
                            world, w_min_full, w_max_full, obs_bins, sens, xyz_w_f32
                        )
                    except UnsupportedGPUSceneError as err:
                        return self._fallback_or_raise(
                            str(err), err,
                            tasks, render, update, render_args, render_kwargs, update_args, update_kwargs,
                            quiet=quiet,
                        )

                    # Each hero-4 ray evaluates 4 spectral bins simultaneously on non-dispersive paths.
                    # For spectral_rays == 1: K=1 (traces observer.pixel_samples hero-4 rays across all obs_bins).
                    # For spectral_rays >= 4 (e.g. prism.py with 32): K=spectral_rays//4 gives identical
                    # non-dispersive bin coverage with 4x fewer primary rays.
                    k_mult = max(1, int(observer.spectral_rays) // 4)
                    hero_spp = int(observer.pixel_samples) * k_mult
                    opt_cam_hero = {
                        "origin": np.array([origin.x, origin.y, origin.z], dtype=np.float32),
                        "right": np.array([right.x, right.y, right.z], dtype=np.float32),
                        "up": np.array([up.x, up.y, up.z], dtype=np.float32),
                        "forward": np.array([forward.x, forward.y, forward.z], dtype=np.float32),
                        "image_start_x": float(image_start_x),
                        "image_start_y": float(image_start_y),
                        "image_delta": float(image_delta),
                        "sensitivity": sens,
                        "spp": hero_spp,
                        "max_depth": int(template.max_depth),
                        "extinction_min_depth": int(template.extinction_min_depth),
                        "extinction_prob": float(template.extinction_prob),
                        "importance_sampling": 1 if template.importance_sampling else 0,
                        "important_path_weight": float(template.important_path_weight),
                        "seed": run_seed,
                    }
                    mean_xyz, var_xyz, total_rays_hero = self._backend.render_pinhole_optical_hero4(
                        handle, opt_cam_hero, coords_u32, min(self.batch_spp, 32), 65536
                    )
                    var_scale = 1.0 / float(k_mult)
                    for pipe in pipelines:
                        bulk_update_rgb_pipeline_2d_xyz(pipe, coords_u32, mean_xyz, var_xyz, var_scale)
                    bulk_update_observer_stats(observer, int(total_rays_hero), len(tasks))
                    return

                n_bins = int(template.bins)
                w_min = float(template.min_wavelength)
                w_max = float(template.max_wavelength)
                dw = (w_max - w_min) / float(n_bins)

                xyz_table = (
                    np.asarray(resample_ciexyz(w_min, w_max, n_bins), dtype=np.float64)
                    if is_pinhole_rgb
                    else None
                )
                power_filters = [
                    extract_power_pipeline_filter(p, slice_id) if isinstance(p, PowerPipeline2D) else None
                    for p in pipelines
                ]

                opt_cam_base = {
                    "origin": np.array([origin.x, origin.y, origin.z], dtype=np.float32),
                    "right": np.array([right.x, right.y, right.z], dtype=np.float32),
                    "up": np.array([up.x, up.y, up.z], dtype=np.float32),
                    "forward": np.array([forward.x, forward.y, forward.z], dtype=np.float32),
                    "image_start_x": float(image_start_x),
                    "image_start_y": float(image_start_y),
                    "image_delta": float(image_delta),
                    "sensitivity": sens,
                    "spp": int(observer.pixel_samples),
                    "max_depth": int(template.max_depth),
                    "extinction_min_depth": int(template.extinction_min_depth),
                    "extinction_prob": float(template.extinction_prob),
                    "importance_sampling": 1 if template.importance_sampling else 0,
                    "important_path_weight": float(template.important_path_weight),
                    "seed": run_seed,
                }

                total_rays_all = 0
                for b in range(n_bins):
                    bw0 = w_min + b * dw
                    bw1 = w_min + (b + 1) * dw
                    try:
                        handle, _, _ = self._prepare_scene_for_optical(world, bw0, bw1)
                    except UnsupportedGPUSceneError as err:
                        return self._fallback_or_raise(
                            str(err), err,
                            tasks, render, update, render_args, render_kwargs, update_args, update_kwargs,
                            quiet=quiet,
                        )
                    opt_cam = dict(opt_cam_base)
                    opt_cam["slice_id"] = int(slice_id) * 1024 + b
                    mean_1d, var_1d, b_rays = self._backend.render_pinhole_optical_mono(
                        handle, opt_cam, coords_u32, min(self.batch_spp, 32), 65536
                    )
                    total_rays_all += int(b_rays)

                    for pipe, pfilt in zip(pipelines, power_filters):
                        if isinstance(pipe, RGBPipeline2D):
                            sc = dw * sens
                            bulk_update_rgb_pipeline_2d(
                                pipe,
                                coords_u32,
                                mean_1d,
                                var_1d,
                                float(xyz_table[b, 0]) * sc,
                                float(xyz_table[b, 1]) * sc,
                                float(xyz_table[b, 2]) * sc,
                            )
                        else:
                            p_sc = float(pfilt[b]) * dw * (1.0 if isinstance(pipe, RadiancePipeline2D) else sens)
                            bulk_update_power_pipeline_2d_coords(pipe, coords_u32, mean_1d, var_1d, p_sc)

                bulk_update_observer_stats(observer, total_rays_all, len(tasks))
                return

            unique_filters, filter_keys, pipe_to_chan = self._deduplicate_filters(pipelines, slice_id, False)
            try:
                handle, chan_data = self._prepare_scene_and_channels(world, template, unique_filters, filter_keys)
            except UnsupportedGPUSceneError:
                # Automatically upgrade to full spectral 2D GPU kernel + exact filter projection
                # (handles 3D BeamMaterial volumes, narrowband Doppler/Zeeman filters, Stark lines, etc.)
                if not tasks:
                    return
                coords_u32 = self._get_tasks_coords_u32(tasks)
                try:
                    handle, spec_data = self._prepare_scene_and_spectral(world, template)
                except UnsupportedGPUSceneError as err:
                    return self._fallback_or_raise(
                        str(err), err,
                        tasks, render, update, render_args, render_kwargs, update_args, update_kwargs,
                        quiet=quiet,
                    )

                delta_wl = float(spec_data.max_wavelength - spec_data.min_wavelength) / float(spec_data.bins)
                filter_matrix = np.ascontiguousarray(
                    np.stack([f * delta_wl for f in unique_filters], axis=0), dtype=np.float64
                )
                spp_2d = int(observer.pixel_samples)
                spec_cam_dict = {
                    "origin": np.array([origin.x, origin.y, origin.z], dtype=np.float32),
                    "right": np.array([right.x, right.y, right.z], dtype=np.float32),
                    "up": np.array([up.x, up.y, up.z], dtype=np.float32),
                    "forward": np.array([forward.x, forward.y, forward.z], dtype=np.float32),
                    "image_start_x": float(image_start_x),
                    "image_start_y": float(image_start_y),
                    "image_delta": float(image_delta),
                    "sensitivity": sens,
                    "spp": spp_2d,
                    "bins": int(spec_data.bins),
                    "min_wavelength": float(spec_data.min_wavelength),
                    "max_wavelength": float(spec_data.max_wavelength),
                    "max_depth": int(template.max_depth),
                    "extinction_min_depth": int(template.extinction_min_depth),
                    "extinction_prob": float(template.extinction_prob),
                    "seed": run_seed,
                }
                mean_f, var_f, total_rays = self._backend.render_pinhole_spectral(
                    handle, spec_cam_dict, coords_u32, min(self.batch_spp, 64), filter_matrix
                )
                for pipe, ch_idx in zip(pipelines, pipe_to_chan):
                    p_sc = 1.0 if isinstance(pipe, RadiancePipeline2D) else sens
                    bulk_update_power_pipeline_2d_coords(
                        pipe,
                        coords_u32,
                        np.ascontiguousarray(mean_f[:, ch_idx], dtype=np.float64),
                        np.ascontiguousarray(var_f[:, ch_idx], dtype=np.float64),
                        p_sc,
                    )
                bulk_update_observer_stats(observer, int(total_rays), len(tasks))
                return

            cam_dict = {
                "origin": np.array([origin.x, origin.y, origin.z], dtype=np.float32),
                "right": np.array([right.x, right.y, right.z], dtype=np.float32),
                "up": np.array([up.x, up.y, up.z], dtype=np.float32),
                "forward": np.array([forward.x, forward.y, forward.z], dtype=np.float32),
                "image_start_x": float(image_start_x),
                "image_start_y": float(image_start_y),
                "image_delta": float(image_delta),
                "sensitivity": sens,
                "nx": int(nx),
                "ny": int(ny),
                "spp": int(observer.pixel_samples),
                "max_depth": int(template.max_depth),
                "extinction_min_depth": int(template.extinction_min_depth),
                "extinction_prob": float(template.extinction_prob),
                "n_channels": int(chan_data.n_channels),
                "output_mode": int(chan_data.output_mode),
                "seed": run_seed,
            }

            eff_batch_spp = max(1, min(self.batch_spp, 524288 // max(1, nx * ny)))
            mean_rad, var_rad, total_rays = self._backend.render_pinhole_power(
                handle, cam_dict, chan_data.chan_scales, eff_batch_spp
            )

            is_full_frame = len(tasks) == nx * ny
            mask_tasks = None if is_full_frame else tasks

            for pipe, ch_idx in zip(pipelines, pipe_to_chan):
                if mean_rad.ndim == 2:
                    m_arr = mean_rad
                    v_arr = var_rad
                else:
                    m_arr = np.ascontiguousarray(mean_rad[:, :, ch_idx], dtype=np.float64)
                    v_arr = np.ascontiguousarray(var_rad[:, :, ch_idx], dtype=np.float64)

                if not isinstance(pipe, RadiancePipeline2D) and sens != 1.0:
                    m_arr = np.ascontiguousarray(m_arr * sens, dtype=np.float64)
                    v_arr = np.ascontiguousarray(v_arr * (sens * sens), dtype=np.float64)

                bulk_update_power_pipeline_2d(pipe, m_arr, v_arr, mask_tasks)

            bulk_update_observer_stats(observer, int(total_rays), len(tasks))
            return

        # 0D Observer path (FibreOptic / SightLine)
        total_samples = int(sum(t[0] for t in tasks))
        if total_samples <= 0:
            return

        if is_fibre:
            obs_type = OBS_FIBREOPTIC
            fibre_radius = float(observer.radius)
            fibre_cos_max = float(math.cos(math.radians(observer.acceptance_angle)))
        else:
            obs_type = OBS_SIGHTLINE
            fibre_radius = 0.0
            fibre_cos_max = 1.0

        obs_base = {
            "origin": np.array([origin.x, origin.y, origin.z], dtype=np.float32),
            "right": np.array([right.x, right.y, right.z], dtype=np.float32),
            "up": np.array([up.x, up.y, up.z], dtype=np.float32),
            "forward": np.array([forward.x, forward.y, forward.z], dtype=np.float32),
            "fibre_radius": fibre_radius,
            "fibre_cos_max": fibre_cos_max,
            "sensitivity": sens,
            "total_samples": total_samples,
            "max_depth": int(template.max_depth),
            "extinction_min_depth": int(template.extinction_min_depth),
            "extinction_prob": float(template.extinction_prob),
            "obs_type": obs_type,
            "seed": run_seed,
        }

        # Path A: Full high-resolution spectral pipelines (Spectrometer / SpectralRadiance0D / SpectralPower0D)
        if is_0d_spectral:
            try:
                handle, spec_data = self._prepare_scene_and_spectral(world, template)
            except UnsupportedGPUSceneError as err:
                return self._fallback_or_raise(
                    str(err), err,
                    tasks, render, update, render_args, render_kwargs, update_args, update_kwargs,
                    quiet=quiet,
                )

            spec_obs_dict = dict(obs_base)
            spec_obs_dict["bins"] = int(spec_data.bins)
            spec_obs_dict["min_wavelength"] = float(spec_data.min_wavelength)
            spec_obs_dict["max_wavelength"] = float(spec_data.max_wavelength)

            mean_spec, var_spec, total_rays = self._backend.render_observer0d_spectral(
                handle, spec_obs_dict, None, min(self.batch_samples_0d, 4096)
            )

            for pipe in pipelines:
                if isinstance(pipe, SpectralRadiancePipeline0D) or sens == 1.0:
                    pipe.update(slice_id, (mean_spec, var_spec), total_samples)
                else:
                    pipe.update(
                        slice_id,
                        (
                            np.ascontiguousarray(mean_spec * sens, dtype=np.float64),
                            np.ascontiguousarray(var_spec * (sens * sens), dtype=np.float64),
                        ),
                        total_samples,
                    )

            bulk_update_observer_stats(observer, int(total_rays), len(tasks))
            return

        # Path B: Filtered 0D pipelines (Polychromator / RadiancePipeline0D / PowerPipeline0D)
        # Try fast collapsed multi-channel path first; if Doppler/Zeeman or broadband wall variation
        # requires full spectral resolution, automatically upgrade to the Phase 2 spectral kernel!
        unique_filters, filter_keys, pipe_to_chan = self._deduplicate_filters(pipelines, slice_id, True)
        try:
            handle, chan_data = self._prepare_scene_and_channels(world, template, unique_filters, filter_keys)
            obs_dict = dict(obs_base)
            obs_dict["n_channels"] = int(chan_data.n_channels)
            obs_dict["output_mode"] = int(chan_data.output_mode)
            mean_1d, var_1d, total_rays = self._backend.render_observer0d(
                handle, obs_dict, chan_data.chan_scales, self.batch_samples_0d
            )
        except UnsupportedGPUSceneError:
            # Automatically upgrade to full high-res spectral GPU kernel + exact filter projection
            try:
                handle, spec_data = self._prepare_scene_and_spectral(world, template)
            except UnsupportedGPUSceneError as err:
                return self._fallback_or_raise(
                    str(err), err,
                    tasks, render, update, render_args, render_kwargs, update_args, update_kwargs,
                    quiet=quiet,
                )

            delta_wl = float(spec_data.max_wavelength - spec_data.min_wavelength) / float(spec_data.bins)
            filter_matrix = np.ascontiguousarray(
                np.stack([f * delta_wl for f in unique_filters], axis=0), dtype=np.float64
            )
            spec_obs_dict = dict(obs_base)
            spec_obs_dict["bins"] = int(spec_data.bins)
            spec_obs_dict["min_wavelength"] = float(spec_data.min_wavelength)
            spec_obs_dict["max_wavelength"] = float(spec_data.max_wavelength)

            mean_1d, var_1d, total_rays = self._backend.render_observer0d_spectral(
                handle, spec_obs_dict, filter_matrix, min(self.batch_samples_0d, 4096)
            )

        for pipe, ch_idx in zip(pipelines, pipe_to_chan):
            idx = 0 if len(mean_1d) == 1 else ch_idx
            m_val = float(mean_1d[idx])
            v_val = float(var_1d[idx])
            if not isinstance(pipe, RadiancePipeline0D) and sens != 1.0:
                m_val *= sens
                v_val *= sens * sens
            update_power_pipeline_0d(pipe, slice_id, m_val, v_val, total_samples)

        bulk_update_observer_stats(observer, int(total_rays), len(tasks))

    def observe_chords(self, observers) -> None:
        """
        Observe a fan/array of 0D ``FibreOptic`` and/or ``SightLine`` observers
        in batched Metal GPU dispatches (all compatible chords in a single
        command buffer + GPU-side per-chord reduction).

        Populates every observer's pipelines identically to calling
        ``for obs in observers: obs.observe()``, while avoiding per-chord
        GPU pipeline drains and saturating high-core-count Apple Silicon GPUs
        (M4 / M4 Pro / M4 Max).

        Observers with incompatible settings or unsupported scenes fall back
        transparently to ``obs.observe()`` when ``self.fallback=True``.
        """
        obs_list = list(observers)
        if not obs_list:
            return

        if not self._is_backend_available():
            if not self.fallback:
                raise RuntimeError(f"{self._backend_name} GPU ray tracing is not available on this system.")
            for obs in obs_list:
                obs.observe()
            return

        # Partition observers into compatible GPU fan groups
        groups: Dict[Tuple, List] = {}
        fallback_obs: List = []

        for obs in obs_list:
            if not isinstance(obs, (FibreOptic, SightLine)):
                fallback_obs.append(obs)
                continue
            pipes = obs.pipelines
            if not pipes:
                fallback_obs.append(obs)
                continue
            is_spec = all(isinstance(p, SpectralPowerPipeline0D) for p in pipes)
            is_mono = all(isinstance(p, PowerPipeline0D) for p in pipes)
            if not (is_spec or is_mono):
                fallback_obs.append(obs)
                continue
            world = obs.root
            if world is None or type(world).__name__ != "World":
                fallback_obs.append(obs)
                continue
            key = (
                id(world),
                float(obs.min_wavelength),
                float(obs.max_wavelength),
                int(obs.spectral_bins),
                int(obs.spectral_rays),
                int(obs.pixel_samples),
                int(obs.ray_max_depth),
                int(obs.ray_extinction_min_depth),
                float(obs.ray_extinction_prob),
                "spec" if is_spec else "mono",
            )
            groups.setdefault(key, []).append(obs)

        for obs in fallback_obs:
            if not self.fallback:
                raise UnsupportedGPUSceneError(
                    f"observe_chords() requires FibreOptic/SightLine with supported 0D pipelines "
                    f"(got {type(obs).__name__})."
                )
            obs.observe()

        for key, grp in groups.items():
            obs0 = grp[0]
            world = obs0.root
            mode = key[-1]
            total_samples = int(obs0.pixel_samples)
            if total_samples <= 0:
                continue

            slices = obs0._slice_spectrum()
            templates = obs0._generate_templates(slices)

            # Pack chord geometries into float32[N_chords, 16]
            n_chords = len(grp)
            chords_arr = np.empty((n_chords, 16), dtype=np.float32)
            sens_list = []
            for k, obs in enumerate(grp):
                to_w = obs.to_root()
                orig = Point3D(0.0, 0.0, 0.0).transform(to_w)
                rvec = Vector3D(1.0, 0.0, 0.0).transform(to_w)
                uvec = Vector3D(0.0, 1.0, 0.0).transform(to_w)
                fvec = Vector3D(0.0, 0.0, 1.0).transform(to_w)
                s_val = float(obs.sensitivity)
                sens_list.append(s_val)
                if isinstance(obs, FibreOptic):
                    rad = float(obs.radius)
                    cmax = float(math.cos(math.radians(obs.acceptance_angle)))
                    type_f = 1.0
                else:
                    rad = 0.0
                    cmax = 1.0
                    type_f = 0.0
                chords_arr[k] = (
                    orig.x, orig.y, orig.z, rad,
                    rvec.x, rvec.y, rvec.z, cmax,
                    uvec.x, uvec.y, uvec.z, type_f,
                    fvec.x, fvec.y, fvec.z, s_val,
                )

            # Verify scene compatibility before initialising pipelines
            prepared_slices = []
            try:
                for slice_id, template in enumerate(templates):
                    handle, spec_data = self._prepare_scene_and_spectral(world, template)
                    prepared_slices.append((slice_id, template, handle, spec_data))
            except UnsupportedGPUSceneError as err:
                if not self.fallback:
                    raise
                warnings.warn(
                    f"MetalEngine.observe_chords falling back to per-chord observe(): {err}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                for obs in grp:
                    obs.observe()
                continue

            for obs in grp:
                obs._initialise_pipelines(
                    obs.min_wavelength, obs.max_wavelength, obs.spectral_bins, slices, obs.quiet
                )

            for slice_id, template, handle, spec_data in prepared_slices:
                # Ensure GPU spectral buffers match this slice (multi-slice passes upload each slice in turn)
                if len(prepared_slices) > 1:
                    handle, spec_data = self._prepare_scene_and_spectral(world, template)
                run_seed = self._make_seed(slice_id)
                spec_obs_dict = {
                    "total_samples": total_samples,
                    "bins": int(spec_data.bins),
                    "min_wavelength": float(spec_data.min_wavelength),
                    "max_wavelength": float(spec_data.max_wavelength),
                    "max_depth": int(template.max_depth),
                    "extinction_min_depth": int(template.extinction_min_depth),
                    "extinction_prob": float(template.extinction_prob),
                    "seed": run_seed,
                }

                if mode == "spec":
                    mean_all, var_all, _rays_all = self._backend.render_fan_spectral(
                        handle, chords_arr, spec_obs_dict, None, min(self.batch_samples_0d, 4096)
                    )
                    for k, obs in enumerate(grp):
                        s_val = sens_list[k]
                        mk = np.ascontiguousarray(mean_all[k], dtype=np.float64)
                        vk = np.ascontiguousarray(var_all[k], dtype=np.float64)
                        for pipe in obs.pipelines:
                            if isinstance(pipe, SpectralRadiancePipeline0D) or s_val == 1.0:
                                pipe.update(slice_id, (mk, vk), total_samples)
                            else:
                                pipe.update(
                                    slice_id,
                                    (
                                        np.ascontiguousarray(mk * s_val, dtype=np.float64),
                                        np.ascontiguousarray(vk * (s_val * s_val), dtype=np.float64),
                                    ),
                                    total_samples,
                                )
                else:
                    # Deduplicate filters across all chords in the fan
                    all_pipes = []
                    chord_pipe_slices = []
                    cursor = 0
                    for obs in grp:
                        ps = list(obs.pipelines)
                        all_pipes.extend(ps)
                        chord_pipe_slices.append((cursor, cursor + len(ps)))
                        cursor += len(ps)
                    unique_filters, _fkeys, pipe_to_chan = self._deduplicate_filters(all_pipes, slice_id, True)
                    delta_wl = float(spec_data.max_wavelength - spec_data.min_wavelength) / float(spec_data.bins)
                    filter_matrix = np.ascontiguousarray(
                        np.stack([f * delta_wl for f in unique_filters], axis=0), dtype=np.float64
                    )
                    mean_all, var_all, _rays_all = self._backend.render_fan_spectral(
                        handle, chords_arr, spec_obs_dict, filter_matrix, min(self.batch_samples_0d, 4096)
                    )
                    for k, obs in enumerate(grp):
                        s_val = sens_list[k]
                        p0, p1 = chord_pipe_slices[k]
                        for pipe, ch_idx in zip(obs.pipelines, pipe_to_chan[p0:p1]):
                            m_val = float(mean_all[k, ch_idx])
                            v_val = float(var_all[k, ch_idx])
                            if not isinstance(pipe, RadiancePipeline0D) and s_val != 1.0:
                                m_val *= s_val
                                v_val *= s_val * s_val
                            update_power_pipeline_0d(pipe, slice_id, m_val, v_val, total_samples)

            for obs in grp:
                obs._finalise_pipelines()

    def observe_stokes(
        self,
        observer,
        ref_axis: Optional[Vector3D] = None,
        detector_mueller: Optional[np.ndarray] = None,
        samples: Optional[int] = None,
        max_depth: Optional[int] = None,
    ):
        """
        GPU-accelerated polarized Stokes-Mueller observation for SightLine, FibreOptic,
        and PinholeCamera observers. Falls back transparently to CPU ``observe_stokes``
        when ``fallback=True`` and the scene or backend does not support GPU Stokes tracing.
        """
        from raysect.optical.ray import Ray
        from raysect.optical.observer.stokes import (
            StokesObservation0D,
            StokesObservation2D,
            observe_stokes_0d,
            observe_stokes_2d,
        )

        def _cpu_fallback(reason: str, exc: Optional[Exception] = None):
            if not self.fallback and exc is not None:
                raise exc
            if not self.fallback:
                raise RuntimeError(reason)
            warnings.warn(f"{type(self).__name__}.observe_stokes falling back to CPU: {reason}", RuntimeWarning, stacklevel=2)
            if hasattr(observer, "pixels"):
                return observe_stokes_2d(observer, ref_axis=ref_axis, detector_mueller=detector_mueller, samples=samples, max_depth=max_depth)
            return observe_stokes_0d(observer, ref_axis=ref_axis, detector_mueller=detector_mueller, samples=samples, max_depth=max_depth)

        if not self._is_backend_available() or not hasattr(self._backend, "render_observer0d_stokes"):
            return _cpu_fallback(f"{self._backend_name} Stokes kernel unavailable")

        world = observer.root
        min_wl = float(observer.min_wavelength)
        max_wl = float(observer.max_wavelength)
        bins = int(observer.spectral_bins)
        dw = (max_wl - min_wl) / bins
        wls = np.linspace(min_wl + 0.5 * dw, max_wl - 0.5 * dw, bins)
        n_samp = int(samples if samples is not None else observer.pixel_samples)
        lim_depth = int(max_depth if max_depth is not None else observer.ray_max_depth)

        template = Ray(Point3D(0, 0, 0), Vector3D(0, 0, 1), min_wl, max_wl, bins, max_depth=lim_depth, extinction_min_depth=min(3, lim_depth))
        try:
            handle, _spec_data = self._prepare_scene_and_spectral(world, template, allow_optical=True)
        except Exception as exc:
            return _cpu_fallback(str(exc), exc)

        if self._stokes_shader_src is None:
            self._stokes_shader_src = _load_stokes_shader_source()

        tf = observer.to_root()
        orig = Point3D(0.0, 0.0, 0.0).transform(tf)
        right = Vector3D(1.0, 0.0, 0.0).transform(tf).normalise()
        up = Vector3D(0.0, 1.0, 0.0).transform(tf).normalise()
        fwd = Vector3D(0.0, 0.0, 1.0).transform(tf).normalise()

        ref_w = right if ref_axis is None else ref_axis.normalise()
        ref_f32 = np.array([ref_w.x, ref_w.y, ref_w.z], dtype=np.float32)
        dm = np.eye(4, dtype=np.float32) if detector_mueller is None else np.ascontiguousarray(detector_mueller, dtype=np.float32)
        if dm.shape != (4, 4):
            return _cpu_fallback("GPU Stokes kernel currently supports wavelength-independent (4, 4) detector_mueller")

        run_seed = self._make_seed(0)
        if hasattr(observer, "pixels"):
            nx, ny = int(observer.pixels[0]), int(observer.pixels[1])
            image_width = 2.0 * math.tan(0.5 * math.radians(float(observer.fov)))
            dp = image_width / nx
            cam_dict = {
                "nx": nx,
                "ny": ny,
                "total_samples": n_samp,
                "bins": bins,
                "min_wavelength": min_wl,
                "max_wavelength": max_wl,
                "max_depth": lim_depth,
                "seed": run_seed,
                "origin": (orig.x, orig.y, orig.z),
                "right": (right.x, right.y, right.z),
                "up": (up.x, up.y, up.z),
                "forward": (fwd.x, fwd.y, fwd.z),
                "image_start_x": 0.5 * nx * dp,
                "image_start_y": 0.5 * ny * dp,
                "image_delta": dp,
                "sensitivity": 1.0,
            }
            mean = self._backend.render_pinhole_stokes(handle, self._stokes_shader_src, cam_dict, ref_f32, dm)
            return StokesObservation2D(
                wavelengths=wls,
                mean=mean,
                variance=np.zeros_like(mean),
                samples_count=n_samp,
                delta_wavelength=dw,
                bounces=None,
            )

        is_fibre = 1.0 if isinstance(observer, FibreOptic) else 0.0
        rad = float(observer.radius) if is_fibre > 0.5 else 0.0
        cos_max = math.cos(math.radians(float(observer.acceptance_angle))) if is_fibre > 0.5 else 1.0
        obs_dict = {
            "total_samples": n_samp,
            "bins": bins,
            "min_wavelength": min_wl,
            "max_wavelength": max_wl,
            "max_depth": lim_depth,
            "seed": run_seed,
            "obs_is_fibre": is_fibre,
            "origin": (orig.x, orig.y, orig.z),
            "right": (right.x, right.y, right.z),
            "up": (up.x, up.y, up.z),
            "forward": (fwd.x, fwd.y, fwd.z),
            "radius": rad,
            "cos_max": cos_max,
            "sensitivity": 1.0,
        }
        mean, var = self._backend.render_observer0d_stokes(handle, self._stokes_shader_src, obs_dict, ref_f32, dm)
        return StokesObservation0D(
            wavelengths=wls,
            mean=mean,
            variance=var,
            samples_count=n_samp,
            delta_wavelength=dw,
            reference_axis=ref_w,
            bounces=None,
        )


class CUDAEngine(MetalEngine):
    """
    NVIDIA CUDA GPU ray-tracing RenderEngine for Raysect/CHERAB observers (Linux).

    Uses pure CUDA with a 2-level SAH BVH (no OptiX SDK required) and shares the
    exact same scene compiler, spectral physics kernels, and observer API as
    ``MetalEngine``. Transparently falls back to ``MulticoreEngine`` when
    ``fallback=True`` and CUDA is unavailable.
    """

    _backend_name: str = "CUDA"
    _needs_shader_source: bool = False

    def _resolve_backend(self):
        return _cuda_backend


class GPUEngine(MetalEngine):
    """
    Cross-platform GPU ray-tracing RenderEngine (Apple Metal on macOS, NVIDIA CUDA on Linux).

    Automatically selects the active native GPU backend on the host platform,
    and falls back cleanly to ``MulticoreEngine`` when ``fallback=True`` and no
    GPU backend is available.
    """

    def _resolve_backend(self):
        if is_metal_available():
            self._backend_name = "Metal"
            self._needs_shader_source = True
            return _metal_backend
        if is_cuda_available():
            self._backend_name = "CUDA"
            self._needs_shader_source = False
            return _cuda_backend
        self._backend_name = "GPU"
        self._needs_shader_source = False
        return None
