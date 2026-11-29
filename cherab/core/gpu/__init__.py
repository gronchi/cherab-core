"""
GPU ray-tracing backends for CHERAB/Raysect.

Provides drop-in GPU ``RenderEngine`` implementations:
- ``GPUEngine``: cross-platform auto-selecting engine (Apple Metal on macOS, NVIDIA CUDA on Linux)
- ``MetalEngine``: Apple Metal hardware ray-tracing engine (macOS)
- ``CUDAEngine``: NVIDIA CUDA ray-tracing engine with 2-level SAH BVH (Linux)
and backend-agnostic scene compilation utilities (``GPUSceneCompiler``).
"""

from cherab.core.gpu.scene_compiler import (
    CompiledChannelData,
    CompiledGPUScene,
    CompiledSpectralData,
    GPUSceneCompiler,
    UnsupportedGPUSceneError,
)
from cherab.core.gpu.metal_engine import (
    CUDAEngine,
    GPUEngine,
    MetalEngine,
    cuda_device_info,
    gpu_device_info,
    is_cuda_available,
    is_gpu_available,
    is_metal_available,
    metal_device_info,
)

__all__ = [
    "CUDAEngine",
    "CompiledChannelData",
    "CompiledGPUScene",
    "CompiledSpectralData",
    "GPUEngine",
    "GPUSceneCompiler",
    "MetalEngine",
    "UnsupportedGPUSceneError",
    "cuda_device_info",
    "gpu_device_info",
    "is_cuda_available",
    "is_gpu_available",
    "is_metal_available",
    "metal_device_info",
]
