"""Tests for device + dtype selection logic."""

import pytest
import torch

from quikqwen import device as device_mod


@pytest.fixture
def fake_torch(monkeypatch):
    """Patch torch's CUDA/ROCm probes. Returns a setter helper."""

    def configure(*, cuda: bool, rocm: bool):
        cuda_available = cuda or rocm
        cuda_version = "12.1" if cuda and not rocm else None
        hip_version = "6.4" if rocm else None
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
        monkeypatch.setattr(torch.version, "cuda", cuda_version, raising=False)
        monkeypatch.setattr(torch.version, "hip", hip_version, raising=False)

    return configure


def test_cuda_path(fake_torch, monkeypatch):
    monkeypatch.delenv("QUIKQWEN_DTYPE", raising=False)
    fake_torch(cuda=True, rocm=False)
    device, dtype, backend = device_mod.select_device(force_gpu=False)
    assert device == "cuda:0"
    assert backend == "CUDA"
    assert dtype == torch.bfloat16


def test_rocm_path(fake_torch, monkeypatch):
    monkeypatch.delenv("QUIKQWEN_DTYPE", raising=False)
    fake_torch(cuda=False, rocm=True)
    device, dtype, backend = device_mod.select_device(force_gpu=False)
    assert device == "cuda:0"  # ROCm aliases CUDA APIs
    assert backend == "ROCm"
    assert dtype == torch.bfloat16


def test_cpu_fallback(fake_torch, monkeypatch):
    monkeypatch.delenv("QUIKQWEN_DTYPE", raising=False)
    fake_torch(cuda=False, rocm=False)
    device, dtype, backend = device_mod.select_device(force_gpu=False)
    assert device == "cpu"
    assert backend == "CPU"
    assert dtype == torch.float32


def test_force_gpu_no_device_raises(fake_torch):
    fake_torch(cuda=False, rocm=False)
    with pytest.raises(RuntimeError, match="No GPU detected"):
        device_mod.select_device(force_gpu=True)


def test_dtype_override_argument(fake_torch, monkeypatch):
    monkeypatch.delenv("QUIKQWEN_DTYPE", raising=False)
    fake_torch(cuda=True, rocm=False)
    _, dtype, _ = device_mod.select_device(force_gpu=False, dtype_override="fp16")
    assert dtype == torch.float16


def test_dtype_env_var(fake_torch, monkeypatch):
    monkeypatch.setenv("QUIKQWEN_DTYPE", "fp32")
    fake_torch(cuda=True, rocm=False)
    _, dtype, _ = device_mod.select_device(force_gpu=False)
    assert dtype == torch.float32


def test_dtype_argument_beats_env_var(fake_torch, monkeypatch):
    monkeypatch.setenv("QUIKQWEN_DTYPE", "fp32")
    fake_torch(cuda=True, rocm=False)
    _, dtype, _ = device_mod.select_device(force_gpu=False, dtype_override="fp16")
    assert dtype == torch.float16


def test_invalid_dtype_raises(fake_torch, monkeypatch):
    monkeypatch.delenv("QUIKQWEN_DTYPE", raising=False)
    fake_torch(cuda=True, rocm=False)
    with pytest.raises(ValueError, match="Unknown dtype"):
        device_mod.select_device(force_gpu=False, dtype_override="int8")


def test_select_attn_impl_default(monkeypatch):
    monkeypatch.delenv("QUIKQWEN_ATTN", raising=False)
    assert device_mod.select_attn_impl() == "sdpa"


def test_select_attn_impl_env_override(monkeypatch):
    monkeypatch.setenv("QUIKQWEN_ATTN", "flash_attention_2")
    assert device_mod.select_attn_impl() == "flash_attention_2"
