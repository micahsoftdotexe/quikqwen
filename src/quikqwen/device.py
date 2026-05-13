"""GPU/CPU device + dtype selection.

Centralizes the CUDA-vs-ROCm-vs-CPU detection so callers don't have to know
which PyTorch build is installed. ROCm PyTorch reuses CUDA-named APIs
(``torch.cuda.is_available()`` returns True), so we discriminate via
``torch.version.hip``.
"""

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


_DTYPE_LABELS = ("bf16", "fp16", "fp32")


def _resolve_dtype(label: str, backend: str) -> "torch.dtype":
    import torch
    mapping = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    if label not in mapping:
        valid = ", ".join(_DTYPE_LABELS)
        raise ValueError(f"Unknown dtype '{label}'. Valid: {valid}")
    return mapping[label]


def select_device(
    force_gpu: bool = False,
    dtype_override: str | None = None,
) -> "tuple[str, torch.dtype, str]":
    """Pick the best available device + dtype.

    Args:
        force_gpu: If True and no GPU is available, raise instead of falling back to CPU.
        dtype_override: ``"bf16"``, ``"fp16"``, or ``"fp32"``. Falls back to
            the ``QUIKQWEN_DTYPE`` env var, then to a backend-appropriate default.

    Returns:
        Tuple of ``(device_str, torch.dtype, backend_label)``.
        ``backend_label`` is one of ``"CUDA"``, ``"ROCm"``, ``"CPU"``.
    """
    import torch
    cuda_available = torch.cuda.is_available()
    is_rocm = bool(getattr(torch.version, "hip", None))

    if cuda_available:
        device = "cuda:0"
        backend = "ROCm" if is_rocm else "CUDA"
    else:
        if force_gpu:
            raise RuntimeError(
                "No GPU detected but --gpu was specified. "
                "Install a CUDA or ROCm build of PyTorch, or omit --gpu to use CPU."
            )
        device = "cpu"
        backend = "CPU"

    label = dtype_override or os.environ.get("QUIKQWEN_DTYPE")
    if label is None:
        label = "fp32" if backend == "CPU" else "bf16"
    dtype = _resolve_dtype(label, backend)

    return device, dtype, backend


def select_attn_impl(env_default: str = "sdpa") -> str:
    """Read ``QUIKQWEN_ATTN`` env var, or return the default ('sdpa')."""
    return os.environ.get("QUIKQWEN_ATTN", env_default)
