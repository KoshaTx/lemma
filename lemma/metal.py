"""Apple Silicon Metal / MPS backend for Lemma.

Provides two clean bridges without modifying Lemma's Bend Trusted Computing Base:
  1. `msl_to_cuda_subset` / `lift_metal`: lowers Lemma-subset Metal Shading Language
     (`.metal`) kernels into Lemma's canonical CUDA lifter subset and lifts them into
     `lemma.core.Program` equation IR so Bend can formally verify `.metal` kernels.
  2. `compile_metal` / `MetalKernel`: compiles and executes verified `.metal` kernels
     natively on Apple Silicon GPUs via `torch.mps.compile_shader`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from . import core, cuda
from .clang import Reject

_MSL_QUALIFIERS = re.compile(r"\b(device|constant|threadgroup|thread)\s+")
_MSL_BUFFER_ATTR = re.compile(r"\s*\[\[\s*(?:buffer\(\d+\)|thread_position_in_grid|thread_position_in_threadgroup|threadgroup_position_in_grid|threads_per_threadgroup)\s*\]\]")
_KERNEL_HEADER = re.compile(r"\bkernel\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\((.*?)\)\s*\{", re.S)
_METAL_INCLUDE = re.compile(r"^\s*(?:#include\s+<metal_stdlib>|using\s+namespace\s+metal\s*;)\s*$", re.M)


def available() -> bool:
    """Return True if Apple Silicon Metal shader compilation is available via PyTorch MPS."""
    try:
        import torch
        return bool(torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"))
    except Exception:
        return False


def msl_to_cuda_subset(msl_src: str) -> str:
    """Translate a Lemma-subset Metal Shading Language kernel into Lemma's CUDA lifter subset.

    Accepted MSL kernel shape:
        kernel void NAME(
            device float* out [[buffer(0)]],
            const device float* a [[buffer(1)]],
            uint i [[thread_position_in_grid]]
        ) { ... }
    """
    cleaned = _METAL_INCLUDE.sub("", msl_src).strip()
    if not _KERNEL_HEADER.search(cleaned):
        raise Reject("expected a Metal `kernel void NAME(...)` definition")

    def _rewrite_header(match: re.Match[str]) -> str:
        name, raw_params = match.group(1), match.group(2)
        cuda_params: list[str] = []
        grid_var: str | None = None
        for part in [p.strip() for p in raw_params.split(",") if p.strip()]:
            if "[[thread_position_in_grid]]" in part:
                stripped = _MSL_BUFFER_ATTR.sub("", part).strip()
                tokens = stripped.split()
                grid_var = tokens[-1] if tokens else "i"
                continue
            param = _MSL_BUFFER_ATTR.sub("", part)
            param = _MSL_QUALIFIERS.sub("", param).strip()
            cuda_params.append(param)
        if grid_var is None:
            raise Reject(f"Metal kernel `{name}` must declare a `[[thread_position_in_grid]]` parameter")
        if grid_var != "i":
            raise Reject(f"Metal kernel `{name}` must name its grid index `i` (got `{grid_var}`)")
        return (
            f"__global__ void {name}({', '.join(cuda_params)}) {{\n"
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
        )

    translated = _KERNEL_HEADER.sub(_rewrite_header, cleaned)
    # Map Metal standard math names to CUDA float32 intrinsics accepted by Lemma's lifter
    for msl_fn, cuda_fn in (
        ("exp", "expf"),
        ("log", "logf"),
        ("sqrt", "sqrtf"),
        ("fmax", "fmaxf"),
        ("max", "fmaxf"),
    ):
        translated = re.sub(rf"\b{msl_fn}\s*\(", f"{cuda_fn}(", translated)
    return translated


def lift_metal(msl_src: str, spec: core.Program) -> core.Program:
    """Lift a Metal Shading Language (`.metal`) kernel directly into Lemma's core Equation IR."""
    cuda_src = msl_to_cuda_subset(msl_src)
    return cuda.lift(cuda_src, spec)


@dataclass
class MetalKernel:
    """Compiled Apple Silicon Metal compute kernel backed by `torch.mps.compile_shader`."""

    name: str
    source: str
    _lib: object

    def __call__(self, *arrays: np.ndarray, out_shape: tuple[int, ...], threads: int | None = None) -> np.ndarray:
        import torch

        if not available():
            raise RuntimeError("Apple Silicon MPS / Metal shader compilation is not available on this host")
        out_t = torch.empty(out_shape, dtype=torch.float32, device="mps")
        in_tensors = [
            torch.as_tensor(np.ascontiguousarray(a), device="mps", dtype=torch.int32 if np.issubdtype(a.dtype, np.integer) else torch.float32)
            for a in arrays
        ]
        n_threads = int(threads if threads is not None else out_t.numel())
        fn = getattr(self._lib, self.name)
        fn(out_t, *in_tensors, threads=n_threads)
        torch.mps.synchronize()
        return out_t.detach().cpu().numpy()


def compile_metal(msl_src: str, fn_name: str) -> MetalKernel:
    """Compile a Metal Shading Language kernel natively on Apple Silicon via PyTorch MPS."""
    if not available():
        raise RuntimeError("Apple Silicon MPS / Metal shader compilation is not available on this host")
    import torch

    lib = torch.mps.compile_shader(msl_src)
    return MetalKernel(name=fn_name, source=msl_src, _lib=lib)
