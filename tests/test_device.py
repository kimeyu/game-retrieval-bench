import sys
import types

import pytest

from game_retrieval_bench.retrieval.device import assert_cpu, cpu_device


def _fake_torch(cuda_available: bool):
    return types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: cuda_available)
    )


def test_cpu_device_is_cpu():
    assert cpu_device() == "cpu"


def test_assert_cpu_passes_when_no_cuda(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(False))
    assert_cpu()  # must not raise


def test_assert_cpu_raises_when_cuda_present(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(True))
    with pytest.raises(RuntimeError):
        assert_cpu()


def test_assert_cpu_allow_gpu_override(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(True))
    assert_cpu(allow_gpu=True)  # explicit override must not raise


def test_assert_cpu_tolerates_torch_absent(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # simulate import failure path
    # When torch is not importable, the guard is a no-op (nothing to guard yet).
    assert_cpu()
