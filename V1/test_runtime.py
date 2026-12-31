"""The portability policy must prevent native DSL dispatch without dropping CUDA."""
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from halludet.runtime import configure_runtime, prepare_environment, smoke_check


def test_environment_setup_needs_only_standard_library_and_precedes_torch():
    project = str(Path(__file__).resolve().parent)
    code = ("import sys;sys.dont_write_bytecode=True;sys.path.insert(0," + repr(project) + ");"
            "import runtime;assert 'torch' not in sys.modules;"
            "r=runtime.prepare_environment();assert not r['torch_already_imported'];"
            "assert 'torch' not in sys.modules;"
            "import os;assert os.environ['TORCH_DISABLE_NATIVE_JIT']=='1';"
            "assert os.environ['TORCH_COMPILE_DISABLE']=='1'")
    result = subprocess.run([sys.executable, "-S", "-c", code], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


def test_policy_updates_an_already_imported_backend_and_keeps_cuda_enabled(monkeypatch):
    calls = []
    fake = SimpleNamespace(__version__="test", backends=SimpleNamespace(
        python_native=SimpleNamespace(disable_dispatch_keys=lambda *keys: calls.append(keys))),
        cuda=SimpleNamespace(is_available=lambda: True))
    monkeypatch.setenv("TORCH_DISABLE_NATIVE_JIT", "0")
    monkeypatch.setenv("TORCH_COMPILE_DISABLE", "0")
    report = configure_runtime(fake)
    assert calls == [("CUDA",)]
    assert report["native_cuda_overrides"] == "disabled"
    assert report["method"] == "torch.backends.python_native.disable_dispatch_keys"
    assert fake.cuda.is_available()
    assert os.environ["TORCH_DISABLE_NATIVE_JIT"] == os.environ["TORCH_COMPILE_DISABLE"] == "1"


def test_registry_fallback_for_builds_without_public_backend_api():
    calls = []
    fake = SimpleNamespace(__version__="test", backends=SimpleNamespace(), _native=SimpleNamespace(
        registry=SimpleNamespace(deregister_op_overrides=lambda **kwargs: calls.append(kwargs))))
    report = configure_runtime(fake)
    assert calls == [{"disable_dispatch_keys": "CUDA"}]
    assert report["native_cuda_overrides"] == "disabled"


def test_old_torch_without_native_overrides_needs_no_private_patch():
    fake = SimpleNamespace(__version__="2.6.0", backends=SimpleNamespace())
    report = configure_runtime(fake)
    assert report["native_cuda_overrides"] == "not_available"
    assert report["method"] == "environment"


def test_backend_disable_failure_stops_with_actionable_message():
    def fail(*args):
        raise RuntimeError("flags are frozen")
    fake = SimpleNamespace(__version__="test", backends=SimpleNamespace(
        python_native=SimpleNamespace(disable_dispatch_keys=fail)))
    with pytest.raises(RuntimeError, match="Kernel.*yeniden başlat") as caught:
        configure_runtime(fake)
    assert "flags are frozen" in str(caught.value)


def test_native_feature_without_any_disable_api_is_not_silently_accepted():
    fake = SimpleNamespace(__version__="test", backends=SimpleNamespace(), _native=SimpleNamespace())
    with pytest.raises(RuntimeError, match="kapatılamadı"):
        configure_runtime(fake)


def test_cpu_smoke_checks_bmm_sdpa_gradients_and_restores_rng():
    before = torch.get_rng_state().clone()
    report = smoke_check(device="cpu", torch_module=torch)
    assert report["status"] == "passed" and report["device"] == "cpu"
    assert report["checks"] == ["outer_product_bmm_forward_backward", "sdpa_forward_backward"]
    assert torch.equal(before, torch.get_rng_state())


def test_requested_cuda_is_never_silently_changed_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="GPU ve CUDA"):
        smoke_check(device="cuda", torch_module=torch)


def test_exact_outer_product_failure_is_detected_before_training(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("Python.h native dispatch failure")
    monkeypatch.setattr(torch, "bmm", fail)
    with pytest.raises(RuntimeError, match="eğitim başlatılmadı") as caught:
        smoke_check(device="cpu", torch_module=torch)
    assert "Python.h native dispatch failure" in str(caught.value)


def test_real_registry_removes_a_cuda_override_without_starting_cuda():
    """Exercise the actual native registration/filter path in a child process.

    A CPU wheel can register a CUDA dispatch slot without launching CUDA. The
    test proves teardown of that override, not execution on a real GPU.
    """
    pytest.importorskip("torch._native.registry")
    project = str(Path(__file__).resolve().parent)
    code = """
import sys
sys.dont_write_bytecode = True
import torch
from torch._native import registry
# Install a dummy fallback CUDA kernel so this works with a CPU-only wheel.
fallback = torch.library.Library('aten', 'IMPL', 'CUDA')
fallback.impl('bmm', lambda a, b: a)
registry.register_op_override('halludet_test', 'aten', 'bmm', 'CUDA',
                              cond=lambda *a, **k: True, impl=lambda a, b: a)
registry._register_all_overrides()
def active_bmm_override():
    libraries = (registry._aten_override_libs if hasattr(registry, '_aten_override_libs')
                 else registry._override_libs)
    return any(key[-2:] == ('bmm', 'CUDA') for key in libraries)
assert active_bmm_override()
from halludet.runtime import configure_runtime
report = configure_runtime(torch)
assert report['native_cuda_overrides'] == 'disabled'
assert not active_bmm_override()
# Ordinary ATen CPU math remains correct after the process-wide CUDA policy.
a=torch.randn(2,8,1);b=torch.randn(2,1,16)
assert torch.allclose(torch.bmm(a,b), a*b)
"""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([sys.executable, "-c", "import sys;sys.path.insert(0," + repr(project) + ")\n" + code],
                            text=True, capture_output=True, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
