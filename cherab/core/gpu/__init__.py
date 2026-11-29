"""
GPU ray-tracing backends for CHERAB/Raysect.

Provides a drop-in Apple Metal hardware ray-tracing ``RenderEngine``
(``MetalEngine``) and backend-agnostic scene compilation utilities
(``GPUSceneCompiler``).
"""

from cherab.core.gpu.scene_compiler import (
    CompiledChannelData,
    CompiledGPUScene,
    CompiledSpectralData,
    GPUSceneCompiler,
    UnsupportedGPUSceneError,
)
from cherab.core.gpu.metal_engine import (
    MetalEngine,
    is_metal_available,
    metal_device_info,
)

__all__ = [
    "CompiledChannelData",
    "CompiledGPUScene",
    "CompiledSpectralData",
    "GPUSceneCompiler",
    "MetalEngine",
    "UnsupportedGPUSceneError",
    "is_metal_available",
    "metal_device_info",
]
